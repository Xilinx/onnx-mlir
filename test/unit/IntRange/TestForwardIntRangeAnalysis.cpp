/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 */

#include "src/Dialect/ONNX/BackwardIntRangeAnalysis.hpp"
#include "src/Dialect/ONNX/BackwardIntRangeInterface.hpp"
#include "src/Dialect/ONNX/ForwardIntRangeAnalysis.hpp"
#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <string>

using namespace mlir;
using namespace onnx_mlir;

namespace {

ConstantIntRanges sInterval(unsigned width, int64_t lo, int64_t hi) {
  return ConstantIntRanges::fromSigned(
      APInt(width, lo, true), APInt(width, hi, true));
}

ConstantIntRanges uInterval(unsigned width, uint64_t lo, uint64_t hi) {
  return ConstantIntRanges::fromUnsigned(
      APInt(width, lo, false), APInt(width, hi, false));
}

class Test {
public:
  Test() {
    DialectRegistry registry;
    registry.insert<ONNXDialect, func::FuncDialect>();
    registerONNXAllIntRangeInterfaceExternalModels(registry);
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  }

  void check(bool cond, StringRef msg) {
    if (!cond) {
      llvm::errs() << "FAILED: " << msg << "\n";
      good = false;
    }
  }

  void checkSignedRange(const DataFlowSolver &solver, Value value,
      unsigned width, int64_t lo, int64_t hi, StringRef msg) {
    IntegerValueRange range = lookupForwardIntRange(solver, value);
    bool ok = !range.isUninitialized() &&
              range.getValue().smin() == APInt(width, lo, true) &&
              range.getValue().smax() == APInt(width, hi, true);
    check(ok, msg);
  }

  void checkUnsignedRange(const DataFlowSolver &solver, Value value,
      unsigned width, uint64_t lo, uint64_t hi, StringRef msg) {
    IntegerValueRange range = lookupForwardIntRange(solver, value);
    bool ok = !range.isUninitialized() &&
              range.getValue().umin() == APInt(width, lo, false) &&
              range.getValue().umax() == APInt(width, hi, false);
    check(ok, msg);
  }

  MLIRContext context;
  bool good = true;
};

void dynamicSingletonBounds(Test &t) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @dynamic(%x: tensor<?xi64>) -> tensor<?xi64> {
      %one = "onnx.Constant"() {value = dense<1> : tensor<i64>} : () -> tensor<i64>
      %id = "onnx.Identity"(%x) : (tensor<?xi64>) -> tensor<?xi64>
      %sum = "onnx.Add"(%id, %one) : (tensor<?xi64>, tensor<i64>) -> tensor<?xi64>
      return %sum : tensor<?xi64>
    }
  )mlir",
      &t.context);
  t.check(static_cast<bool>(mod), "parse dynamic singleton module");
  auto fn = *mod->getOps<func::FuncOp>().begin();
  Value x = fn.getArgument(0);
  Value id = (*fn.getOps<ONNXIdentityOp>().begin()).getResult();
  Value sum = (*fn.getOps<ONNXAddOp>().begin()).getResult();

  ForwardIntRangeAnalysisOptions options;
  options.entryRanges.try_emplace(x, sInterval(64, 0, 0));
  auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
  t.check(static_cast<bool>(solver), "dynamic singleton solver succeeds");
  t.checkSignedRange(*solver, id, 64, 0, 0,
      "dynamic tensor singleton survives Identity without SplatElementsAttr "
      "crash");
  t.checkSignedRange(*solver, sum, 64, 1, 1,
      "dynamic tensor singleton propagates through Add");
}

void invalidEntrySeedsIgnored(Test &t) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @bad_seeds(%x: tensor<4xi32>, %y: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
      %ix = "onnx.Identity"(%x) : (tensor<4xi32>) -> tensor<4xi32>
      %iy = "onnx.Identity"(%y) : (tensor<4xi32>) -> tensor<4xi32>
      return %ix, %iy : tensor<4xi32>, tensor<4xi32>
    }
  )mlir",
      &t.context);
  t.check(static_cast<bool>(mod), "parse invalid seeds module");
  auto fn = *mod->getOps<func::FuncOp>().begin();
  auto ret = cast<func::ReturnOp>(fn.front().getTerminator());

  ForwardIntRangeAnalysisOptions options;
  // Mismatched width (64 for i32) and inverted interval [10, 5].
  options.entryRanges.try_emplace(fn.getArgument(0), sInterval(64, 0, 10));
  options.entryRanges.try_emplace(
      fn.getArgument(1), ConstantIntRanges{APInt(32, 10), APInt(32, 5),
                             APInt(32, 10), APInt(32, 5)});
  auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
  t.check(static_cast<bool>(solver), "solver succeeds with invalid seeds");
  t.check(lookupForwardIntRange(*solver, ret.getOperand(0)) ==
              IntegerValueRange::getMaxRange(ret.getOperand(0)),
      "width-mismatched entry seed falls back to full range");
  t.check(lookupForwardIntRange(*solver, ret.getOperand(1)) ==
              IntegerValueRange::getMaxRange(ret.getOperand(1)),
      "inverted entry seed falls back to full range");
}

void lazyAndEagerConstantsWithCache(Test &t) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @consts(%x: tensor<4xi64>) -> (tensor<4xi64>, tensor<4xi64>, tensor<2xf32>) {
      %used = "onnx.Constant"() {value = dense<[2, 5]> : tensor<2xi64>} : () -> tensor<2xi64>
      %unused = "onnx.Constant"() {value = dense<[10, 20, 30, 40]> : tensor<4xi64>} : () -> tensor<4xi64>
      %flt = "onnx.Constant"() {value = dense<[1.0, 2.0]> : tensor<2xf32>} : () -> tensor<2xf32>
      %c = "onnx.Constant"() {value = dense<3> : tensor<i64>} : () -> tensor<i64>
      %sum = "onnx.Add"(%x, %c) : (tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
      %id = "onnx.Identity"(%used) : (tensor<2xi64>) -> tensor<2xi64>
      return %sum, %unused, %flt : tensor<4xi64>, tensor<4xi64>, tensor<2xf32>
    }
  )mlir",
      &t.context);
  t.check(static_cast<bool>(mod), "parse constants module");
  auto fn = *mod->getOps<func::FuncOp>().begin();
  SmallVector<ONNXConstantOp> consts(fn.getOps<ONNXConstantOp>());
  Value used = consts[0].getResult();
  Value unused = consts[1].getResult();
  Value flt = consts[2].getResult();
  Value c = consts[3].getResult();
  Value sum = (*fn.getOps<ONNXAddOp>().begin()).getResult();

  // Lazy mode: only constants consumed by an analyzed op are evaluated.
  ConstantIntRangeCache cache;
  {
    ForwardIntRangeAnalysisOptions options;
    options.lazyConstants = true;
    options.constantCache = &cache;
    options.entryRanges.try_emplace(fn.getArgument(0), sInterval(64, 0, 7));
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "lazy constant solver succeeds");
    t.checkSignedRange(
        *solver, sum, 64, 3, 10, "lazy constant consumed by Add");
    t.check(cache.contains(used) && cache.contains(c),
        "consumed constants populated shared cache");
    t.check(!cache.contains(unused) && !cache.contains(flt),
        "unconsumed constants skipped in lazy mode");
    t.check(lookupForwardIntRange(*solver, unused).isUninitialized(),
        "unconsumed constant stays uninitialized in lazy mode");
  }

  // Direct helper populates cache on demand and returns nullopt for floats.
  auto unusedRange = inferConstantIntRange(unused, &cache);
  t.check(unusedRange && unusedRange->smin() == APInt(64, 10, true) &&
              unusedRange->smax() == APInt(64, 40, true),
      "inferConstantIntRange evaluates constant on demand");
  t.check(!inferConstantIntRange(flt, &cache).has_value(),
      "inferConstantIntRange returns nullopt for float constant");
  t.check(cache.contains(unused) && cache.contains(flt),
      "direct inferConstantIntRange caches results including nullopt");

  // Eager mode evaluates unconsumed constants during solver traversal.
  {
    ConstantIntRangeCache eagerCache;
    ForwardIntRangeAnalysisOptions options;
    options.lazyConstants = false;
    options.constantCache = &eagerCache;
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "eager constant solver succeeds");
    t.checkSignedRange(*solver, unused, 64, 10, 40,
        "eager mode evaluates unconsumed integer constant");
    t.check(eagerCache.contains(unused),
        "eager mode populates constant cache for unconsumed constant");
  }
}

void scopeAndExclusions(Test &t) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @excluded(%scores: tensor<1x150xf32>, %x: tensor<4xi64>)
        -> (tensor<1x1xi64>, tensor<4xi64>) {
      %idx = "onnx.ArgMax"(%scores) {axis = 1 : si64, keepdims = 1 : si64, select_last_index = 0 : si64}
        : (tensor<1x150xf32>) -> tensor<1x1xi64>
      %c = "onnx.Constant"() {value = dense<5> : tensor<i64>} : () -> tensor<i64>
      %sum = "onnx.Add"(%x, %c) : (tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
      return %idx, %sum : tensor<1x1xi64>, tensor<4xi64>
    }
  )mlir",
      &t.context);
  t.check(static_cast<bool>(mod), "parse exclusions module");
  auto fn = *mod->getOps<func::FuncOp>().begin();
  auto argmax = *fn.getOps<ONNXArgMaxOp>().begin();
  auto cst = *fn.getOps<ONNXConstantOp>().begin();
  auto add = *fn.getOps<ONNXAddOp>().begin();

  // Exclude ArgMax via excludedOps set.
  {
    ForwardIntRangeAnalysisOptions options;
    options.scopeOp = fn.getOperation();
    options.excludedOps.insert(argmax.getOperation());
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "excludedOps solver succeeds");
    t.check(lookupForwardIntRange(*solver, argmax.getResult()) ==
                IntegerValueRange::getMaxRange(argmax.getResult()),
        "excluded ArgMax produces full range");
  }

  // Exclude Constant via excludeOp predicate (even under lazyConstants).
  {
    ConstantIntRangeCache cache;
    ForwardIntRangeAnalysisOptions options;
    options.constantCache = &cache;
    options.entryRanges.try_emplace(fn.getArgument(1), sInterval(64, 0, 10));
    options.excludeOp = [&](Operation *op) { return isa<ONNXConstantOp>(op); };
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "excludeOp predicate solver succeeds");
    t.checkSignedRange(*solver, argmax.getResult(), 64, 0, 149,
        "non-excluded ArgMax produces [0, 149]");
    t.check(!cache.contains(cst.getResult()),
        "excluded Constant is not lazily evaluated");
    t.check(lookupForwardIntRange(*solver, add.getResult()) ==
                IntegerValueRange::getMaxRange(add.getResult()),
        "Add consuming excluded Constant produces full range");
  }

  // Non-matching scopeBlock skips ops outside that block.
  {
    Block otherBlock;
    ForwardIntRangeAnalysisOptions options;
    options.scopeBlock = &otherBlock;
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "scopeBlock solver succeeds");
    t.check(lookupForwardIntRange(*solver, argmax.getResult()) ==
                IntegerValueRange::getMaxRange(argmax.getResult()),
        "op outside scopeBlock receives full range");
  }
}

void bidirectionalRefinementAndContradiction(Test &t) {
  auto mod = parseSourceString<ModuleOp>(R"mlir(
    func.func @bidirectional(%scores: tensor<2x7xf32>, %offset: tensor<2x1xi64>)
        -> (tensor<2x1xi64>, tensor<2x1xi64>) {
      %k = "onnx.Constant"() {value = dense<1> : tensor<1xi64>} : () -> tensor<1xi64>
      %five = "onnx.Constant"() {value = dense<5> : tensor<i64>} : () -> tensor<i64>
      %values, %indices = "onnx.TopK"(%scores, %k) {axis = -1 : si64}
        : (tensor<2x7xf32>, tensor<1xi64>) -> (tensor<2x1xf32>, tensor<2x1xi64>)
      %sum = "onnx.Add"(%offset, %indices)
        : (tensor<2x1xi64>, tensor<2x1xi64>) -> tensor<2x1xi64>
      %sibling = "onnx.Add"(%offset, %five)
        : (tensor<2x1xi64>, tensor<i64>) -> tensor<2x1xi64>
      return %sum, %sibling : tensor<2x1xi64>, tensor<2x1xi64>
    }
  )mlir",
      &t.context);
  t.check(static_cast<bool>(mod), "parse bidirectional module");
  auto fn = *mod->getOps<func::FuncOp>().begin();
  auto ret = cast<func::ReturnOp>(fn.front().getTerminator());
  Value offset = fn.getArgument(1);
  Value sum = ret.getOperand(0);
  Value sibling = ret.getOperand(1);
  Value indices = (*fn.getOps<ONNXTopKOp>().begin()).getIndices();

  ConstantIntRangeCache cache;
  ForwardIntRangeAnalysisOptions fwdOpts;
  fwdOpts.scopeOp = fn.getOperation();
  fwdOpts.constantCache = &cache;
  auto firstSolver = runForwardIntRangeAnalysis(fn, std::move(fwdOpts));
  t.check(static_cast<bool>(firstSolver), "first forward pass succeeds");
  t.checkSignedRange(*firstSolver, indices, 64, 0, 6, "TopK forward [0, 6]");

  BackwardIntRangeAnalysis backward(fn.front());
  backward.seedFromLookup(
      [&](Value v) { return lookupForwardIntRange(*firstSolver, v); });
  backward.seed(sum, sInterval(64, 10, 20));
  t.check(backward.solve(), "backward pass reaches fixed point");

  ForwardIntRangeAnalysisOptions secondOpts;
  secondOpts.scopeOp = fn.getOperation();
  secondOpts.constantCache = &cache;
  for (BlockArgument arg : fn.front().getArguments())
    if (auto r = backward.getRange(arg))
      secondOpts.refinedRanges.try_emplace(arg, *r);
  for (Operation &op : fn.front())
    for (Value res : op.getResults())
      if (auto r = backward.getRange(res))
        secondOpts.refinedRanges.try_emplace(res, *r);

  auto secondSolver = runForwardIntRangeAnalysis(fn, std::move(secondOpts));
  t.check(static_cast<bool>(secondSolver), "second forward pass succeeds");
  t.checkSignedRange(*secondSolver, offset, 64, 4, 20,
      "backward-refined offset [4, 20] applied to entry argument");
  t.checkSignedRange(*secondSolver, sibling, 64, 9, 25,
      "second forward pass propagates refined offset to sibling [9, 25]");

  // Contradictory refinedRanges preserves the forward bound.
  ForwardIntRangeAnalysisOptions conflictOpts;
  conflictOpts.refinedRanges.try_emplace(indices, sInterval(64, 100, 200));
  auto conflictSolver = runForwardIntRangeAnalysis(fn, std::move(conflictOpts));
  t.check(static_cast<bool>(conflictSolver), "conflict solver succeeds");
  t.checkSignedRange(*conflictSolver, indices, 64, 0, 6,
      "contradictory refinedRanges preserves forward TopK bound [0, 6]");
}

void quotientRemainderRefinement(Test &t) {
  // 1. Per-use Cast constants on ui16 (matching vs mismatching factor).
  for (int64_t factor : {80, 81}) {
    std::string source = R"mlir(
      func.func @rem_cast(%x: tensor<1xui16>) -> tensor<1xui16> {
        %divisor = "onnx.Constant"() {value = dense<80> : tensor<i64>} : () -> tensor<i64>
        %factor = "onnx.Constant"() {value = dense<)mlir" +
                         std::to_string(factor) +
                         R"mlir(> : tensor<i64>} : () -> tensor<i64>
        %narrowDivisor = "onnx.Cast"(%divisor) {to = ui16} : (tensor<i64>) -> tensor<ui16>
        %narrowFactor = "onnx.Cast"(%factor) {to = ui16} : (tensor<i64>) -> tensor<ui16>
        %quotient = "onnx.Div"(%x, %narrowDivisor) : (tensor<1xui16>, tensor<ui16>) -> tensor<1xui16>
        %product = "onnx.Mul"(%quotient, %narrowFactor) : (tensor<1xui16>, tensor<ui16>) -> tensor<1xui16>
        %result = "onnx.Sub"(%x, %product) : (tensor<1xui16>, tensor<1xui16>) -> tensor<1xui16>
        return %result : tensor<1xui16>
      }
    )mlir";
    auto mod = parseSourceString<ModuleOp>(source, &t.context);
    t.check(static_cast<bool>(mod), "parse rem_cast module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Value result = (*fn.getOps<ONNXSubOp>().begin()).getResult();

    ForwardIntRangeAnalysisOptions options;
    options.entryRanges.try_emplace(fn.getArgument(0), uInterval(16, 0, 23999));
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "rem_cast solver succeeds");
    t.checkUnsignedRange(*solver, result, 16, 0, factor == 80 ? 79 : 65535,
        factor == 80 ? "matching Cast constants refine remainder to [0, 79]"
                     : "mismatching Cast constants do not refine remainder");

    if (factor == 80) {
      ForwardIntRangeAnalysisOptions disabledOpts;
      disabledOpts.enableQuotientRemainderRefinement = false;
      disabledOpts.entryRanges.try_emplace(
          fn.getArgument(0), uInterval(16, 0, 23999));
      auto disabledSolver =
          runForwardIntRangeAnalysis(fn, std::move(disabledOpts));
      t.check(static_cast<bool>(disabledSolver),
          "disabled quotient-remainder solver succeeds");
      t.checkUnsignedRange(*disabledSolver, result, 16, 0, 65535,
          "disabling quotient-remainder refinement skips non-local rule");
    }
  }

  // 2. Commuted Mul(c, Div(x, c)) with seeded singleton BlockArgument c,
  //    plus unsigned high-bit c = 200 in ui8.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @rem_commuted(%x: tensor<4xui8>, %c: tensor<ui8>) -> tensor<4xui8> {
        %q = "onnx.Div"(%x, %c) : (tensor<4xui8>, tensor<ui8>) -> tensor<4xui8>
        %p = "onnx.Mul"(%c, %q) : (tensor<ui8>, tensor<4xui8>) -> tensor<4xui8>
        %r = "onnx.Sub"(%x, %p) : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xui8>
        return %r : tensor<4xui8>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse rem_commuted module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Value result = (*fn.getOps<ONNXSubOp>().begin()).getResult();

    ForwardIntRangeAnalysisOptions options;
    options.entryRanges.try_emplace(fn.getArgument(1), uInterval(8, 200, 200));
    auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
    t.check(static_cast<bool>(solver), "rem_commuted solver succeeds");
    t.checkUnsignedRange(*solver, result, 8, 0, 199,
        "commuted Mul with seeded ui8 singleton 200 refines to [0, 199]");
  }

  // 3. Signed negative x must NOT be refined to [0, c - 1]; tight x < c keeps
  //    x's tighter bound via intersection.
  {
    auto mod = parseSourceString<ModuleOp>(R"mlir(
      func.func @rem_signed(%x: tensor<4xi32>, %c: tensor<i32>) -> tensor<4xi32> {
        %q = "onnx.Div"(%x, %c) : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
        %p = "onnx.Mul"(%q, %c) : (tensor<4xi32>, tensor<i32>) -> tensor<4xi32>
        %r = "onnx.Sub"(%x, %p) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
        return %r : tensor<4xi32>
      }
    )mlir",
        &t.context);
    t.check(static_cast<bool>(mod), "parse rem_signed module");
    auto fn = *mod->getOps<func::FuncOp>().begin();
    Value result = (*fn.getOps<ONNXSubOp>().begin()).getResult();

    // Negative x in [-10, 100], c = 80: remainder can be negative, so [0, 79]
    // must NOT be applied.
    {
      ForwardIntRangeAnalysisOptions options;
      options.entryRanges.try_emplace(
          fn.getArgument(0), sInterval(32, -10, 100));
      options.entryRanges.try_emplace(fn.getArgument(1), sInterval(32, 80, 80));
      auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
      t.check(static_cast<bool>(solver), "rem_signed negative solver succeeds");
      IntegerValueRange range = lookupForwardIntRange(*solver, result);
      t.check(!range.isUninitialized() && range.getValue().smin().isNegative(),
          "signed negative x retains negative lower bound");
    }

    // Nonnegative x in [0, 10], c = 80: Sub gives [0, 10] which is tighter
    // than [0, 79], so intersection keeps [0, 10].
    {
      ForwardIntRangeAnalysisOptions options;
      options.entryRanges.try_emplace(fn.getArgument(0), sInterval(32, 0, 10));
      options.entryRanges.try_emplace(fn.getArgument(1), sInterval(32, 80, 80));
      auto solver = runForwardIntRangeAnalysis(fn, std::move(options));
      t.check(static_cast<bool>(solver), "rem_signed small x solver succeeds");
      t.checkSignedRange(*solver, result, 32, 0, 10,
          "quotient-remainder intersection preserves tighter [0, 10] bound");
    }
  }
}

} // namespace

int main() {
  Test test;
  dynamicSingletonBounds(test);
  invalidEntrySeedsIgnored(test);
  lazyAndEagerConstantsWithCache(test);
  scopeAndExclusions(test);
  bidirectionalRefinementAndContradiction(test);
  quotientRemainderRefinement(test);
  if (!test.good)
    llvm::errs() << "ONNX forward integer range analysis tests failed\n";
  return !test.good;
}
