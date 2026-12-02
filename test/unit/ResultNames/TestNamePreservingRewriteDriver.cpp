/*
 * SPDX-License-Identifier: Apache-2.0
 * Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
 * affiliates
 */

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Quant/IR/Quant.h"
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/Builders.h"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/Transforms/ResultNamesUpdater.hpp"
#include "src/Pass/Passes.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>

using namespace mlir;
using namespace onnx_mlir;

namespace {

// Compare view mappings independently of when their histories were folded.
bool equivalentHistory(Attribute actual, Attribute expected, Type endpoint) {
  auto left = TensorNameEntry::parse(actual);
  auto right = TensorNameEntry::parse(expected);
  if (left.getAlternatives().size() != 1 ||
      right.getAlternatives().size() != 1 || left.hasUnknown() ||
      right.hasUnknown())
    return false;
  auto a =
      normalizeTensorNameViewHistory(left.getAlternatives().front(), endpoint);
  auto b =
      normalizeTensorNameViewHistory(right.getAlternatives().front(), endpoint);
  return succeeded(a) && succeeded(b) && *a == *b;
}

class ReplaceIdentity : public RewritePattern {
public:
  ReplaceIdentity(MLIRContext *context, bool operationReplacement)
      : RewritePattern("onnx.Identity", 1, context),
        operationReplacement(operationReplacement) {}

  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &rewriter) const override {
    OperationState state(op->getLoc(), "onnx.Transpose");
    state.addOperands(op->getOperands());
    state.addTypes(op->getResultTypes());
    state.addAttribute("perm", rewriter.getI64ArrayAttr({0}));
    Operation *replacement = rewriter.create(state);
    rewriter.modifyOpInPlace(replacement,
        [&] { replacement->setAttr("rewritten", rewriter.getUnitAttr()); });
    if (operationReplacement) {
      rewriter.replaceAllOpUsesWith(op, replacement);
      rewriter.eraseOp(op);
    } else {
      rewriter.replaceOp(op, replacement->getResults());
    }
    return success();
  }

private:
  bool operationReplacement;
};

struct Listener : RewriterBase::Listener {
  unsigned inserted = 0, erased = 0, modified = 0, replaced = 0;
  bool namesVisible = true;

  void notifyOperationInserted(Operation *, OpBuilder::InsertPoint) override {
    ++inserted;
  }
  void notifyOperationErased(Operation *) override { ++erased; }
  void notifyOperationModified(Operation *) override { ++modified; }
  void notifyOperationReplaced(Operation *, ValueRange replacement) override {
    ++replaced;
    namesVisible &= replacement.size() == 1 &&
                    TensorName(replacement.front()).getNameStr() == "logical";
  }
};

OwningOpRef<ModuleOp> parse(MLIRContext &context, bool twoResults) {
  return parseSourceString<ModuleOp>(twoResults ? R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
        %first = "onnx.Identity"(%input) {ResultNames = ["logical"]} : (tensor<2xf32>) -> tensor<2xf32>
        %other = "onnx.Identity"(%input) {ResultNames = ["other"]} : (tensor<2xf32>) -> tensor<2xf32>
        return %first, %other : tensor<2xf32>, tensor<2xf32>
      }
    }
  )mlir"
                                                : R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> tensor<2xf32> {
        %first = "onnx.Identity"(%input) {ResultNames = ["logical"]} : (tensor<2xf32>) -> tensor<2xf32>
        return %first : tensor<2xf32>
      }
    }
  )mlir",
      &context);
}

int testScopeAndListener(MLIRContext &context, bool region) {
  auto module = parse(context, false);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceIdentity>(&context, region);
  FrozenRewritePatternSet frozen(std::move(patterns));
  Listener listener;
  GreedyRewriteConfig config;
  config.enableFolding(false).enableConstantCSE(false).setListener(&listener);
  bool changed = false;
  LogicalResult result =
      region ? applyPatternsGreedilyWithResultNames(
                   function.getBody(), frozen, config, &changed)
             : applyPatternsGreedilyWithResultNames(
                   function.getOperation(), frozen, config, &changed);
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  return failed(result) || !changed || config.getListener() != &listener ||
         listener.replaced != 1 || listener.inserted != 1 ||
         listener.erased != 1 || !listener.modified || !listener.namesVisible ||
         ret.getOperand(0).getDefiningOp()->getName().getStringRef() !=
             "onnx.Transpose" ||
         TensorName(ret.getOperand(0)).getNameStr() != "logical" ||
         failed(verify(*module));
}

int testConfigAndChanged(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @test(%input: tensor<2xf32>) -> tensor<2xf32> {
        %first = "builtin.unrealized_conversion_cast"(%input) {ResultNames = ["logical"]} : (tensor<2xf32>) -> tensor<2xf32>
        return %first : tensor<2xf32>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  FrozenRewritePatternSet empty{RewritePatternSet(&context)};
  GreedyRewriteConfig config;
  config.enableFolding(false);
  bool changed = true;
  auto disabledResult = applyPatternsGreedilyWithResultNames(
      function.getOperation(), empty, config, &changed);
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  if (failed(disabledResult) || changed ||
      !ret.getOperand(0).getDefiningOp<UnrealizedConversionCastOp>()) {
    llvm::errs() << "config_changed disabled: driver_failed="
                 << failed(disabledResult) << " changed=" << changed << "\n";
    return 1;
  }
  config.enableFolding(true);
  auto firstResult = applyPatternsGreedilyWithResultNames(
      function.getOperation(), empty, config, &changed);
  if (failed(firstResult) || !changed) {
    llvm::errs() << "config_changed first: driver_failed="
                 << failed(firstResult) << " changed=" << changed << "\n";
    return 1;
  }
  if (ret.getOperand(0) != function.getArgument(0)) {
    llvm::errs() << "config_changed first: result_is_argument=false\n";
    return 1;
  }
  changed = true;
  return failed(applyPatternsGreedilyWithResultNames(
             function.getBody(), empty, config, &changed)) ||
         changed || failed(verify(*module));
}

int testSelectedOperations(MLIRContext &context) {
  auto module = parse(context, true);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  Operation *selected = ret.getOperand(0).getDefiningOp();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceIdentity>(&context, false);
  FrozenRewritePatternSet frozen(std::move(patterns));
  Listener listener;
  GreedyRewriteConfig config;
  config.setStrictness(GreedyRewriteStrictness::ExistingOps)
      .enableFolding(false)
      .enableConstantCSE(false)
      .setListener(&listener);
  bool changed = false, allErased = false;
  auto result = applyOpPatternsGreedilyWithResultNames(
      ArrayRef<Operation *>(selected), frozen, config, &changed, &allErased);
  return failed(result) || !changed || !allErased || listener.replaced != 1 ||
         listener.inserted != 1 || listener.erased != 1 ||
         !listener.namesVisible ||
         ret.getOperand(0).getDefiningOp()->getName().getStringRef() !=
             "onnx.Transpose" ||
         ret.getOperand(1).getDefiningOp()->getName().getStringRef() !=
             "onnx.Identity" ||
         TensorName(ret.getOperand(1)).getNameStr() != "other" ||
         failed(verify(*module));
}

class ReplaceEmptyReturn : public RewritePattern {
public:
  explicit ReplaceEmptyReturn(MLIRContext *context)
      : RewritePattern("func.return", 1, context) {}

  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &rewriter) const override {
    if (!op->hasAttr("ResultNames"))
      return failure();
    rewriter.create<func::ReturnOp>(op->getLoc());
    rewriter.replaceOp(op, ValueRange{});
    return success();
  }
};

int testDirectUpdaterOverloads(MLIRContext &context) {
  auto module = parse(context, false);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  Operation *original = ret.getOperand(0).getDefiningOp();
  OpBuilder builder(ret);
  OperationState state(original->getLoc(), "onnx.Transpose");
  state.addOperands(original->getOperands());
  state.addTypes(original->getResultTypes());
  state.addAttribute("perm", builder.getI64ArrayAttr({0}));
  Operation *replacement = builder.create(state);
  ResultNamesUpdater updater;
  updater.notifyOperationReplaced(original, replacement);
  if (TensorName(replacement->getResult(0)).getNameStr() != "logical")
    return 1;
  replacement->removeAttr("ResultNames");
  updater.notifyOperationReplaced(original, replacement->getResults());
  if (TensorName(replacement->getResult(0)).getNameStr() != "logical")
    return 1;
  original->setAttr("ResultNames", builder.getArrayAttr({}));
  replacement->setAttr(
      "ResultNames", builder.getArrayAttr({builder.getStringAttr("other")}));
  updater.notifyOperationReplaced(original, replacement);
  updater.notifyOperationReplaced(original, replacement->getResults());
  return TensorName(replacement->getResult(0)).getNameStr() != "other" ||
         failed(verify(*module));
}

int testNoExistingListener(MLIRContext &context) {
  auto module = parse(context, false);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceIdentity>(&context, false);
  GreedyRewriteConfig config;
  config.enableFolding(false).enableConstantCSE(false);
  bool changed = false;
  if (failed(applyPatternsGreedilyWithResultNames(function.getOperation(),
          FrozenRewritePatternSet(std::move(patterns)), config, &changed)))
    return 1;
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  return !changed || TensorName(ret.getOperand(0)).getNameStr() != "logical" ||
         failed(verify(*module));
}

int testGemmRepeatedDataAndBias(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @repeated_data_and_bias() -> tensor<2x2xf32> {
      %old = onnx.Constant {ResultNames = ["original"]} dense<1.0> : tensor<2x2xf32>
      %shared = onnx.Constant {ResultNames = ["shared"]} dense<1.0> : tensor<2x2xf32>
      %gemm = "onnx.Gemm"(%old, %shared, %old) {alpha = 1.0 : f32, beta = 1.0 : f32, transA = 0 : si64, transB = 0 : si64} : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
      return %gemm : tensor<2x2xf32>
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  Operation *gemm =
      function.front().getTerminator()->getOperand(0).getDefiningOp();
  Value old = gemm->getOperand(0);
  Value shared = gemm->getOperand(1);
  ResultNamesUpdater updater(TensorNameMergeMode::PreserveAlternatives);
  PatternRewriter rewriter(&context);
  rewriter.setListener(&updater);
  rewriter.replaceOp(old.getDefiningOp(), ValueRange{shared});
  auto names = getTensorNames(shared);
  if (names.hasUnknown() || names.getAlternatives().size() != 2)
    return 1;
  bool original = false, survivor = false;
  for (ArrayAttr record : names.getAlternatives()) {
    auto name = cast<StringAttr>(record[0]).getValue();
    original |= name == "original";
    survivor |= name == "shared";
  }
  return !original || !survivor || gemm->getOperand(0) != shared ||
         gemm->getOperand(2) != shared || failed(verify(*module));
}

int testEmptyReplacement(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @zero() {
        "func.return"() {ResultNames = []} : () -> ()
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  RewritePatternSet patterns(&context);
  patterns.add<ReplaceEmptyReturn>(&context);
  Listener listener;
  GreedyRewriteConfig config;
  config.setListener(&listener);
  bool changed = false;
  auto result = applyPatternsGreedilyWithResultNames(function.getOperation(),
      FrozenRewritePatternSet(std::move(patterns)), config, &changed);
  return failed(result) || !changed || listener.replaced != 1 ||
         listener.inserted != 1 || listener.erased != 1 ||
         failed(verify(*module));
}

int testEmptyNamesToBlockArgument(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @empty(%input: tensor<2xf32> {onnx.name = "input"}) -> tensor<2xf32> {
        %identity = "builtin.unrealized_conversion_cast"(%input) {ResultNames = []} : (tensor<2xf32>) -> tensor<2xf32>
        return %identity : tensor<2xf32>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  Listener listener;
  GreedyRewriteConfig config;
  config.enableFolding(true).setListener(&listener);
  bool changed = false;
  auto result = applyPatternsGreedilyWithResultNames(function.getBody(),
      FrozenRewritePatternSet{RewritePatternSet(&context)}, config, &changed);
  auto ret = cast<func::ReturnOp>(function.front().getTerminator());
  bool testFailed = failed(result) || !changed || listener.replaced != 1 ||
                    ret.getOperand(0) != function.getArgument(0) ||
                    TensorName(ret.getOperand(0)).getNameStr() != "input" ||
                    failed(verify(*module));
  if (testFailed) {
    llvm::errs() << "empty_names_block_argument: driver_failed="
                 << failed(result) << " changed=" << changed
                 << " replaced=" << listener.replaced
                 << " inserted=" << listener.inserted
                 << " erased=" << listener.erased << " result_is_argument="
                 << (ret.getOperand(0) == function.getArgument(0)) << "\n";
    module->dump();
  }
  return testFailed;
}

int testBackwardEndpoint(MLIRContext &context, bool compatible) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @views(%input: tensor<2x3xi8> {onnx.name = "producer"}) -> tensor<6xi8> {
        %shape32 = onnx.Constant dense<[3, 2]> : tensor<2xi64>
        %shape6 = onnx.Constant dense<[6]> : tensor<1xi64>
        %view = "onnx.Reshape"(%input, %shape32) {allowzero = 0 : si64} : (tensor<2x3xi8>, tensor<2xi64>) -> tensor<3x2xi8>
        %consumer = "onnx.Reshape"(%view, %shape6) {allowzero = 0 : si64} : (tensor<3x2xi8>, tensor<1xi64>) -> tensor<6xi8>
        return %consumer : tensor<6xi8>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto consumer = function.front().getTerminator()->getOperand(0);
  auto view = consumer.getDefiningOp()->getOperand(0);
  TensorName anchor("consumer");
  anchor.push_back(std::make_unique<ReshapeTransform>(ArrayRef<int64_t>{6},
      compatible ? ArrayRef<int64_t>{6} : ArrayRef<int64_t>{2, 3}));
  if (failed(anchor.setTo(consumer)))
    return 1;
  auto original = consumer.getDefiningOp()->getAttr("ResultNames");
  if (!compatible && (TensorName::inferWithUse(view) ||
                         view.getDefiningOp()->hasAttr("ResultNames")))
    return 1;

  auto inferred = TensorName::infer(view);

  TensorName expected(compatible ? "consumer" : "producer");
  if (compatible) {
    expected.push_back(std::make_unique<ReshapeTransform>(
        ArrayRef<int64_t>{6}, ArrayRef<int64_t>{3, 2}));
  } else {
    expected.push_back(std::make_unique<ReshapeTransform>(
        ArrayRef<int64_t>{2, 3}, ArrayRef<int64_t>{3, 2}));
  }
  return !equivalentHistory(inferred.toAttr(&context),
             expected.toAttr(&context), view.getType()) ||
         !equivalentHistory(TensorName(view).toAttr(&context),
             expected.toAttr(&context), view.getType()) ||
         consumer.getDefiningOp()->getAttr("ResultNames") != original ||
         failed(verify(*module));
}

int testForwardEndpointMismatch(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @views(%input: tensor<2x3xf32>) -> tensor<6xf32> {
        %shape32 = onnx.Constant dense<[3, 2]> : tensor<2xi64>
        %shape6 = onnx.Constant dense<[6]> : tensor<1xi64>
        %named = "onnx.Reshape"(%input, %shape32) {allowzero = 0 : si64, ResultNames = [["producer", ["Reshape", [1], []]]]} : (tensor<2x3xf32>, tensor<2xi64>) -> tensor<3x2xf32>
        %view = "onnx.Reshape"(%named, %shape6) {allowzero = 0 : si64} : (tensor<3x2xf32>, tensor<1xi64>) -> tensor<6xf32>
        return %view : tensor<6xf32>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto view = function.front().getTerminator()->getOperand(0);
  auto *named = view.getDefiningOp()->getOperand(0).getDefiningOp();
  auto original = named->getAttr("ResultNames");

  auto inferred = TensorName::inferWithDef(view);

  return bool(inferred) || view.getDefiningOp()->hasAttr("ResultNames") ||
         named->getAttr("ResultNames") != original || failed(verify(*module));
}

int testScalarEndpoint(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    module {
      func.func @views(%input: tensor<1xf32>) -> tensor<1xf32> {
        %scalar_shape = onnx.Constant dense<> : tensor<0xi64>
        %vector_shape = onnx.Constant dense<[1]> : tensor<1xi64>
        %scalar = "onnx.Reshape"(%input, %scalar_shape) {allowzero = 0 : si64, ResultNames = [["producer", ["Reshape", [1], []]]]} : (tensor<1xf32>, tensor<0xi64>) -> tensor<f32>
        %view = "onnx.Reshape"(%scalar, %vector_shape) {allowzero = 0 : si64} : (tensor<f32>, tensor<1xi64>) -> tensor<1xf32>
        return %view : tensor<1xf32>
      }
    }
  )mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto view = function.front().getTerminator()->getOperand(0);
  TensorName expected("producer");

  auto inferred = TensorName::inferWithDef(view);

  return !equivalentHistory(inferred.toAttr(&context),
             expected.toAttr(&context), view.getType()) ||
         !equivalentHistory(TensorName(view).toAttr(&context),
             expected.toAttr(&context), view.getType()) ||
         failed(verify(*module));
}

int testSingletonAxisViewNormalization(MLIRContext &context) {
  auto original =
      ArrayAttr::get(&context, {StringAttr::get(&context, "logical")});
  auto entry = TensorNameEntry::parse(original);
  ReshapeTransform reshape({1, 1, 1, 4096}, {1, 4096, 1, 1});
  TransposeTransform transpose({1, 4096, 1, 1}, {0, 2, 3, 1}, {1, 1, 1, 4096});
  for (unsigned iteration = 0; iteration < 32; ++iteration) {
    entry = entry.appendTransform(reshape, &context)
                .appendTransform(transpose, &context);
    if (entry.toAttr(&context) != original[0])
      return 1;
  }
  auto raw = ArrayAttr::get(&context,
      {original[0], reshape.toAttr(&context), transpose.toAttr(&context)});
  auto endpoint =
      RankedTensorType::get({1, 1, 1, 4096}, Float32Type::get(&context));
  auto normalized = normalizeTensorNameViewHistory(raw, endpoint);
  return failed(normalized) || *normalized != original;
}

int testStoredTransposeComposition(MLIRContext &context) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @names(%x: tensor<2x3x5xf32>) -> tensor<2x3x5xf32> {
      %cancel = "onnx.Identity"(%x)
        : (tensor<2x3x5xf32>) -> tensor<2x3x5xf32>
      %compose = "onnx.Transpose"(%x) {perm = [2, 1, 0]}
        : (tensor<2x3x5xf32>) -> tensor<5x3x2xf32>
      return %cancel : tensor<2x3x5xf32>
    }
  )mlir",
      &context);
  if (!module || failed(verify(*module)))
    return 1;
  auto fn = *module->getOps<func::FuncOp>().begin();
  auto cancel = fn.front().front().getResult(0);
  auto compose = fn.front().front().getNextNode()->getResult(0);
  auto name = StringAttr::get(&context, "A");
  TransposeTransform first({2, 3, 5}, {1, 0, 2}, {3, 2, 5});
  TransposeTransform inverse({3, 2, 5}, {1, 0, 2}, {2, 3, 5});
  TransposeTransform second({3, 2, 5}, {2, 0, 1}, {5, 3, 2});
  TransposeTransform expected({2, 3, 5}, {2, 1, 0}, {5, 3, 2});
  const auto history = [&](const TransposeTransform &last) {
    return ArrayAttr::get(
        &context, {name, first.toAttr(&context), last.toAttr(&context)});
  };
  // Both writers receive histories with two transposes already present.
  if (failed(
          setTensorNames(cancel, TensorNameEntry::parse(history(inverse)))) ||
      failed(TensorName(history(second)).setTo(compose)))
    return 1;
  auto row = [&](Value result) {
    return result.getDefiningOp()->getAttrOfType<ArrayAttr>("ResultNames")[0];
  };
  auto composed = ArrayAttr::get(&context, {name, expected.toAttr(&context)});
  if (row(cancel) != name || row(compose) != composed)
    return 1;
  // A stale endpoint must remain detectable after publication.
  auto stale = history(second);
  return failed(setTensorNames(cancel, TensorNameEntry::parse(stale))) ||
         row(cancel) != stale;
}

int testIdentityExtentHistoryNormalization(MLIRContext &context) {
  auto name = StringAttr::get(&context, "logical");
  TileTransform tile({2, 3}, {1, 1}, {2, 3});
  PadTransform pad({2, 3}, {0, 0}, {0, 0}, {0, 1}, {}, {2, 3});
  SliceTransform slice({2, 3}, {-2, 0}, {2, 3}, {0, 1}, {2, 3});
  auto entry = TensorNameEntry::parse(name);
  for (const Transform *transform : {static_cast<const Transform *>(&tile),
           static_cast<const Transform *>(&pad),
           static_cast<const Transform *>(&slice)}) {
    entry = entry.appendTransform(*transform, &context);
    if (entry.toAttr(&context) != name)
      return 1;
  }
  auto raw = ArrayAttr::get(&context, {name, tile.toAttr(&context)});
  auto normalized = normalizeTensorNameViewHistory(
      raw, RankedTensorType::get({2, 3}, Float32Type::get(&context)));
  return failed(normalized) || (*normalized).size() != 1;
}

int testNonIdentityTileHistoryRemains(MLIRContext &context) {
  auto name = StringAttr::get(&context, "logical");
  TileTransform tile({2, 3}, {2, 1}, {4, 3});
  auto entry = TensorNameEntry::parse(name).appendTransform(tile, &context);
  if (entry.getAlternatives().size() != 1)
    return 1;
  auto normalized =
      normalizeTensorNameViewHistory(entry.getAlternatives().front(),
          RankedTensorType::get({4, 3}, Float32Type::get(&context)));
  return failed(normalized) || (*normalized).size() != 2;
}

int testPadSliceHistoryNormalization(MLIRContext &context) {
  auto name = StringAttr::get(&context, "logical");
  auto entry = TensorNameEntry::parse(name);
  PadTransform pad({2, 3}, {1, 2}, {2, 3}, {0, 1}, {}, {5, 8});
  SliceTransform recover({5, 8}, {1, 2}, {3, 5}, {0, 1}, {2, 3});
  for (unsigned iteration = 0; iteration < 32; ++iteration) {
    entry =
        entry.appendTransform(pad, &context).appendTransform(recover, &context);
    if (entry.toAttr(&context) != name)
      return 1;
  }
  SliceTransform signedRecover({5, 8}, {-4, -6}, {-2, -3}, {0, 1}, {2, 3});
  entry = entry.appendTransform(pad, &context)
              .appendTransform(signedRecover, &context);
  return entry.toAttr(&context) != name;
}

int testPadSliceWithDifferentElementsIsNotIdentity(MLIRContext &context) {
  auto name = StringAttr::get(&context, "logical");
  PadTransform pad({2, 3}, {1, 2}, {2, 3}, {0, 1}, {}, {5, 8});
  SliceTransform shifted({5, 8}, {0, 2}, {2, 5}, {0, 1}, {2, 3});
  auto entry = TensorNameEntry::parse(name)
                   .appendTransform(pad, &context)
                   .appendTransform(shifted, &context);
  if (entry.toAttr(&context) == name || entry.getAlternatives().size() != 1)
    return 1;
  auto normalized =
      normalizeTensorNameViewHistory(entry.getAlternatives().front(),
          RankedTensorType::get({2, 3}, Float32Type::get(&context)));
  return failed(normalized) || (*normalized).size() != 3;
}

int testNonUnitAxisPermutationIsNotIdentity(MLIRContext &context) {
  auto original =
      ArrayAttr::get(&context, {StringAttr::get(&context, "logical")});
  ReshapeTransform expand({2, 3}, {2, 1, 3});
  TransposeTransform transpose({2, 1, 3}, {2, 1, 0}, {3, 1, 2});
  ReshapeTransform collapse({3, 1, 2}, {2, 3});
  auto entry = TensorNameEntry::parse(original)
                   .appendTransform(expand, &context)
                   .appendTransform(transpose, &context)
                   .appendTransform(collapse, &context);
  if (entry.getAlternatives().size() != 1)
    return 1;
  auto normalized =
      normalizeTensorNameViewHistory(entry.getAlternatives().front(),
          RankedTensorType::get({2, 3}, Float32Type::get(&context)));
  return failed(normalized) || *normalized == original;
}

int testIntegerCastHistory(MLIRContext &context) {
  Builder builder(&context);
  auto i8 = builder.getI8Type(), i16 = builder.getI16Type();
  auto ui8 = IntegerType::get(&context, 8, IntegerType::Unsigned);
  auto i4 = builder.getIntegerType(4);
  auto quantized =
      quant::UniformQuantizedType::get(quant::QuantizationFlags::Signed, i8,
          builder.getF32Type(), 0.5, 0, -128, 127);
  if (!isExactIntegerCast(i8, i16) || !isExactIntegerCast(ui8, i16) ||
      !isExactIntegerCast(i4, i8) || isExactIntegerCast(i16, i8) ||
      isExactIntegerCast(i8, ui8) || isExactIntegerCast(ui8, i8) ||
      isExactIntegerCast(
          i8, IntegerType::get(&context, 16, IntegerType::Unsigned)) ||
      isExactIntegerCast(quantized, i16) ||
      isExactIntegerCast(builder.getI1Type(), i8) ||
      isExactIntegerCast(builder.getIntegerType(7), i8) ||
      isExactIntegerCast(builder.getF32Type(), i16))
    return 1;
  IntegerCastTransform wide({4}, i8, i16);
  auto inverse = wide.invert();
  auto *narrow = dyn_cast<IntegerCastTransform>(inverse.get());
  if (!narrow || narrow->getFromDType() != i16 || narrow->getToDType() != i8 ||
      !isa<IntegerCastTransform>(
          fromAttr(cast<ArrayAttr>(wide.toAttr(&context))).get()))
    return 1;
  auto entry = TensorNameEntry::parse(builder.getStringAttr("codes"))
                   .appendTransform(wide, &context);
  auto endpoint = RankedTensorType::get({4}, i16);
  if (validateTensorNameHistory(entry.getAlternatives().front(), endpoint) !=
          TensorNameHistoryValidation::Valid ||
      validateTensorNameHistory(
          entry.getAlternatives().front(), RankedTensorType::get({4}, i8)) !=
          TensorNameHistoryValidation::InvalidTransform)
    return 1;
  auto roundtrip = entry.appendTransform(*inverse, &context);
  auto normalized = normalizeTensorNameViewHistory(
      roundtrip.getAlternatives().front(), RankedTensorType::get({4}, i8));
  // Raw replay retains both casts; comparison may cancel the proved inverse.
  if (roundtrip.getAlternatives().front().size() != 3 || failed(normalized) ||
      normalized->size() != 1)
    return 1;
  auto lossy = TensorNameEntry::parse(builder.getStringAttr("arbitrary_wide"))
                   .appendTransform(*inverse, &context)
                   .appendTransform(wide, &context);
  auto lossyKey =
      normalizeTensorNameViewHistory(lossy.getAlternatives().front(), endpoint);
  if (failed(lossyKey) || lossyKey->size() != 3)
    return 1;
  for (StringRef text : {R"(["E", ["IntegerCast", [4], i8]])",
           R"(["E", ["IntegerCast", [4], i8, f32]])",
           R"(["E", ["IntegerCast", [4], i1, i8]])",
           R"(["E", ["IntegerCast", [4], i7, i8]])"})
    if (TensorNameEntry::parse(parseAttribute(text, &context)).getState() !=
        TensorNameEntry::State::Invalid)
      return 1;
  return 0;
}

int testIntegerCastProducerAlternatives(
    MLIRContext &context, bool xfe = false) {
  auto module = parseSourceString<ModuleOp>(R"mlir(
    func.func @cast(%x: tensor<4xi8> {onnx.name = "P"}) -> tensor<4xi16> {
      %source = "onnx.Identity"(%x) {ResultNames = [[["S"], ["T"]]]}
          : (tensor<4xi8>) -> tensor<4xi8>
      %c = "onnx.Cast"(%source) {to = i16, saturate = 1 : si64}
          : (tensor<4xi8>) -> tensor<4xi16>
      return %c : tensor<4xi16>
    })mlir",
      &context);
  if (!module)
    return 1;
  auto function = *module->getOps<func::FuncOp>().begin();
  auto value = function.front().getTerminator()->getOperand(0);
  if (xfe) {
    auto *old = value.getDefiningOp();
    OpBuilder builder(old);
    auto replacement = XFECastOp::create(builder, old->getLoc(),
        value.getType(), old->getOperand(0), "propagate", "nearest_even",
        "none", builder.getI16Type());
    value.replaceAllUsesWith(replacement.getResult());
    old->erase();
    value = replacement.getResult();
  }
  auto recorded = getRecordedTensorNames(value);
  if (recorded.getAlternatives().size() != 2 || recorded.hasUnknown())
    return 1;
  auto names = inferTensorNamesWithDef(value);
  if (names.getAlternatives().size() != 2 || names.hasUnknown())
    return 1;
  for (auto record : names.getAlternatives())
    if ((cast<StringAttr>(record[0]).getValue() != "S" &&
            cast<StringAttr>(record[0]).getValue() != "T") ||
        record.size() != 2 ||
        validateTensorNameHistory(record, value.getType()) !=
            TensorNameHistoryValidation::Valid)
      return 1;
  return failed(verify(*module));
}

// Reversing metadata swaps kinds; this is not numerical invertibility.
int testQDQMetadataRoundTrip(MLIRContext &context, bool quantize) {
  auto kind =
      quantize ? Transform::Kind::Quantize : Transform::Kind::Dequantize;
  auto reverseKind =
      quantize ? Transform::Kind::Dequantize : Transform::Kind::Quantize;
  Builder builder(&context);
  SmallVector<int64_t> shape{2, 3};
  auto scale = builder.getF64FloatAttr(0.125);
  auto zeroPoint = builder.getIntegerAttr(builder.getIntegerType(16), -3);
  auto expectedAttr = [&](StringRef tag) {
    return builder.getArrayAttr({builder.getStringAttr(tag),
        builder.getI64ArrayAttr(shape), scale, zeroPoint});
  };
  auto check = [&](const Transform &transform, StringRef tag,
                   Transform::Kind expectedKind) {
    auto attr = cast<ArrayAttr>(transform.toAttr(&context));
    bool valid = attr == expectedAttr(tag) &&
                 transform.getKind() == expectedKind &&
                 transform.getInShape() == ArrayRef<int64_t>(shape) &&
                 transform.getOutShape() == ArrayRef<int64_t>(shape);
    if (!valid)
      llvm::errs() << tag << " metadata fields did not round-trip\n";
    auto decoded = fromAttr(attr);
    if (!decoded || decoded->getKind() != expectedKind ||
        decoded->toAttr(&context) != attr) {
      llvm::errs() << tag << " metadata could not be decoded\n";
      valid = false;
    }
    return valid;
  };
  auto originalTag = quantize ? "Quantize" : "Dequantize";
  auto reverseTag = quantize ? "Dequantize" : "Quantize";
  auto original = fromAttr(expectedAttr(originalTag));
  if (!original)
    return 1;
  bool valid = check(*original, originalTag, kind);
  auto reversed = original->invert();
  if (!reversed) {
    llvm::errs() << originalTag << " metadata has no opposite kind\n";
    return 1;
  }
  valid &= check(*reversed, reverseTag, reverseKind);
  auto again = reversed->invert();
  if (!again) {
    llvm::errs() << originalTag << " metadata has no double reverse\n";
    return 1;
  }
  valid &= check(*again, originalTag, kind);
  return valid ? 0 : 1;
}

int testQDQTypedConstructors(MLIRContext &context) {
  Builder builder(&context);
  SmallVector<int64_t> shape{2, 3};
  Type expressed = builder.getF64Type();
  Type codes = builder.getIntegerType(16);
  QuantizeTransform quantize(shape, 0.125, -3, expressed, codes);
  DequantizeTransform dequantize(shape, 0.125, -3, expressed, codes);
  return quantize.getFromDType() == expressed &&
                 quantize.getToDType() == codes &&
                 dequantize.getFromDType() == codes &&
                 dequantize.getToDType() == expressed &&
                 quantize.getScale() == 0.125 &&
                 dequantize.getScale() == 0.125 &&
                 quantize.getZeroPoint() == -3 &&
                 dequantize.getZeroPoint() == -3
             ? 0
             : 1;
}

} // namespace

int main() {
  auto shapeInference = onnx_mlir::createShapeInferencePass();
  if (!shapeInference)
    return 1;
  MLIRContext context;
  context.loadDialect<func::FuncDialect, quant::QuantDialect, ONNXDialect>();
  auto record = [](StringRef name, int result) {
    llvm::errs() << "subcase " << name << ": " << (result ? "FAIL" : "PASS")
                 << "\n";
    return result;
  };
  int failures =
      record("qdq_typed_constructors", testQDQTypedConstructors(context)) +
      record("quantize_metadata_roundtrip",
          testQDQMetadataRoundTrip(context, true)) +
      record("dequantize_metadata_roundtrip",
          testQDQMetadataRoundTrip(context, false)) +
      record("integer_cast_history", testIntegerCastHistory(context)) +
      record("integer_cast_producer_alternatives",
          testIntegerCastProducerAlternatives(context)) +
      record("integer_xfe_cast_producer_alternatives",
          testIntegerCastProducerAlternatives(context, true)) +
      record("stored_transpose_composition",
          testStoredTransposeComposition(context)) +
      record("identity_extent_history_normalization",
          testIdentityExtentHistoryNormalization(context)) +
      record("nonidentity_tile_history_remains",
          testNonIdentityTileHistoryRemains(context)) +
      record("pad_slice_history_normalization",
          testPadSliceHistoryNormalization(context)) +
      record("pad_slice_different_elements_remain",
          testPadSliceWithDifferentElementsIsNotIdentity(context)) +
      record("singleton_axis_view_normalization",
          testSingletonAxisViewNormalization(context)) +
      record("nonunit_axis_permutation_remains",
          testNonUnitAxisPermutationIsNotIdentity(context)) +
      record("scope_operation", testScopeAndListener(context, false)) +
      record("scope_region", testScopeAndListener(context, true)) +
      record("config_changed", testConfigAndChanged(context)) +
      record("selected_operations", testSelectedOperations(context)) +
      record("direct_updater_overloads", testDirectUpdaterOverloads(context)) +
      record("no_existing_listener", testNoExistingListener(context)) +
      record(
          "gemm_repeated_data_and_bias", testGemmRepeatedDataAndBias(context)) +
      record("empty_replacement", testEmptyReplacement(context)) +
      record(
          "empty_names_block_argument", testEmptyNamesToBlockArgument(context));
  DialectRegistry registry;
  registerTensorNameInferenceExternalModels(registry);
  context.appendDialectRegistry(registry);
  failures += record("endpoint_backward_mismatch_fallback",
                  testBackwardEndpoint(context, false)) +
              record("endpoint_backward_valid_priority",
                  testBackwardEndpoint(context, true)) +
              record("endpoint_forward_mismatch",
                  testForwardEndpointMismatch(context)) +
              record("endpoint_scalar", testScalarEndpoint(context));

  if (failures)
    llvm::errs() << failures
                 << " Name-preserving rewrite driver test(s) failed\n";
  return failures;
}
