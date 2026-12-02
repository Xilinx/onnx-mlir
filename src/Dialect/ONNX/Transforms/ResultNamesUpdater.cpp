// Copyright (C) 2022 - 2025 Advanced Micro Devices, Inc. All rights reserved.

#include <deque>
#include <memory>
#include <unordered_set>

#include <llvm/ADT/STLExtras.h>
#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/DialectInterface.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/IR/Value.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <mlir/Pass/Pass.h>
#include <mlir/Support/LLVM.h>
#include <mlir/Support/TypeID.h>
#include <mlir/Transforms/GreedyPatternRewriteDriver.h>

#include "src/Dialect/ONNX/ONNXDialect.hpp"
#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/Transforms/ResultNamesUpdater.hpp"
#include "src/Pass/Passes.hpp"

using namespace mlir;

template <>
struct std::hash<Value> {
  size_t operator()(Value value) const { return hash_value(value); }
};

namespace onnx_mlir {

namespace {

class TensorNameAlternativesPolicy
    : public DialectInterface::Base<TensorNameAlternativesPolicy> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TensorNameAlternativesPolicy)

  explicit TensorNameAlternativesPolicy(Dialect *dialect) : Base(dialect) {}
};

class NamePreservingListener : public RewriterBase::ForwardingListener {
public:
  NamePreservingListener(
      RewriterBase::Listener *listener, TensorNameMergeMode mergeMode)
      : RewriterBase::ForwardingListener(listener), updater(mergeMode) {}

  void notifyOperationReplaced(Operation *op, Operation *replacement) override {
    updater.notifyOperationReplaced(op, replacement);
    ForwardingListener::notifyOperationReplaced(op, replacement);
  }

  void notifyOperationReplaced(
      Operation *op, ValueRange replacements) override {
    updater.notifyOperationReplaced(op, replacements);
    ForwardingListener::notifyOperationReplaced(op, replacements);
  }

private:
  ResultNamesUpdater updater;
};

} // namespace

OpOperand *getSelectedConstantWhereOperand(Value source) {
  auto where = dyn_cast_or_null<ONNXWhereOp>(source.getDefiningOp());
  if (!where)
    return nullptr;
  auto resultType = dyn_cast<RankedTensorType>(source.getType());
  // Equal dynamic or unranked types can still hide runtime broadcasting.
  if (!resultType || !resultType.hasStaticShape())
    return nullptr;
  auto condition = getDenseOrDisposableConstLikeElements(where->getOperand(0));
  if (!condition || !condition.getElementType().isInteger(1) ||
      condition.getNumElements() == 0 || !condition.isSplat())
    return nullptr;
  unsigned index = condition.getSplatValue<APInt>().isOne() ? 1 : 2;
  auto &selected = where->getOpOperand(index);
  return selected.get().getType() == source.getType() ? &selected : nullptr;
}

void enableTensorNameAlternatives(MLIRContext &context) {
  auto *dialect = context.getOrLoadDialect<ONNXDialect>();
  if (!dialect->getRegisteredInterface<TensorNameAlternativesPolicy>())
    dialect->addInterfaces<TensorNameAlternativesPolicy>();
}

TensorNameMergeMode resolveTensorNameMergeMode(
    MLIRContext &context, TensorNameMergeMode mode) {
  if (mode != TensorNameMergeMode::FromContext)
    return mode;
  auto *dialect = context.getLoadedDialect<ONNXDialect>();
  return dialect &&
                 dialect->getRegisteredInterface<TensorNameAlternativesPolicy>()
             ? TensorNameMergeMode::PreserveAlternatives
             : TensorNameMergeMode::Legacy;
}

LogicalResult runCanonicalizerWithResultNames(Operation *scope,
    llvm::function_ref<LogicalResult(const GreedyRewriteConfig &)> run) {
  GreedyRewriteConfig config;
  NamePreservingListener listener(
      nullptr, resolveTensorNameMergeMode(
                   *scope->getContext(), TensorNameMergeMode::FromContext));
  config.setListener(&listener);
  return run(config);
}

LogicalResult applyPatternsGreedilyWithResultNames(Operation *op,
    const FrozenRewritePatternSet &patterns, GreedyRewriteConfig config,
    bool *changed, TensorNameMergeMode mergeMode) {
  NamePreservingListener listener(config.getListener(),
      resolveTensorNameMergeMode(*op->getContext(), mergeMode));
  config.setListener(&listener);
  return mlir::applyPatternsGreedily(op, patterns, config, changed);
}

LogicalResult applyPatternsGreedilyWithResultNames(Region &region,
    const FrozenRewritePatternSet &patterns, GreedyRewriteConfig config,
    bool *changed, TensorNameMergeMode mergeMode) {
  NamePreservingListener listener(config.getListener(),
      resolveTensorNameMergeMode(*region.getContext(), mergeMode));
  config.setListener(&listener);
  return mlir::applyPatternsGreedily(region, patterns, config, changed);
}

LogicalResult applyOpPatternsGreedilyWithResultNames(ArrayRef<Operation *> ops,
    const FrozenRewritePatternSet &patterns, GreedyRewriteConfig config,
    bool *changed, bool *allErased, TensorNameMergeMode mergeMode) {
  if (!ops.empty())
    mergeMode =
        resolveTensorNameMergeMode(*ops.front()->getContext(), mergeMode);
  NamePreservingListener listener(config.getListener(), mergeMode);
  config.setListener(&listener);
  return mlir::applyOpPatternsGreedily(
      ops, patterns, config, changed, allErased);
}

namespace {

bool hasRecords(const TensorNameEntry &entry) {
  return !entry.getAlternatives().empty();
}

bool hasUnknownBarrier(const TensorNameEntry &entry) {
  return entry.getState() == TensorNameEntry::State::Unknown &&
         !entry.isLegacyEmptyResult();
}

bool needsNameInference(Value value) {
  auto entry = getTensorNames(value);
  return !hasRecords(entry) &&
         !entry.blocksSingleNameFallback(/*allowEmptyResultName=*/true) &&
         entry.getState() != TensorNameEntry::State::NoOverride;
}

void inferReplacementOperandNames(ValueRange operands) {
  std::unordered_set<Value> worklist;
  std::deque<Value> pending(operands.begin(), operands.end());
  while (!pending.empty()) {
    Value value = pending.front();
    pending.pop_front();
    if (!needsNameInference(value) || !worklist.insert(value).second)
      continue;
    if (Operation *producer = value.getDefiningOp())
      for (Value operand : producer->getOperands())
        pending.push_back(operand);
  }
  size_t previousSize;
  do {
    previousSize = worklist.size();
    for (Value value : worklist)
      if (hasRecords(onnx_mlir::inferTensorNames(value))) {
        worklist.erase(value);
        break;
      }
  } while (!worklist.empty() && worklist.size() < previousSize);
}

// A proven whole branch may supply a disappearing Where's identity, but it
// cannot replace the Where's independently recorded result frontier.
bool snapshotSelectedWhereTensorNames(Value source) {
  auto *selected = getSelectedConstantWhereOperand(source);
  if (!selected)
    return false;
  auto names = getTensorNames(source);
  if (names.getState() == TensorNameEntry::State::Absent ||
      names.isLegacyEmptyResult())
    names = getRecordedTensorNames(selected->get());
  if (names.getState() == TensorNameEntry::State::Invalid)
    names = TensorNameEntry::explicitUnknown();
  if (!names.isLegacyEmptyResult() &&
      (names.getState() == TensorNameEntry::State::Known ||
          names.getState() == TensorNameEntry::State::Unknown))
    (void)setTensorNames(source, names);
  return true;
}

// Preserve a disappearing view's effective recorded identity for the
// existing replacement-transfer API without overwriting an independently
// recorded result frontier.
void snapshotReplacementSourceNames(
    Value source, Value replacement, bool inferSource) {
  source.getContext()->executeAction<SnapshotTensorNamesAction>(
      [&] {
        if (!inferSource)
          return;
        if (snapshotSelectedWhereTensorNames(source))
          return;
        if (!isa<ONNXReshapeOp, ONNXTransposeOp>(source.getDefiningOp())) {
          (void)inferTensorNamesWithDef(source);
          return;
        }
        auto current = getTensorNames(source);
        if (current.getState() != TensorNameEntry::State::Absent &&
            !current.isLegacyEmptyResult())
          return;
        auto names = getRecordedTensorNames(source);
        if (names.getState() == TensorNameEntry::State::Invalid)
          names = TensorNameEntry::explicitUnknown();
        if (!names.isLegacyEmptyResult())
          (void)setTensorNames(source, names);
      },
      ArrayRef<IRUnit>{source, replacement}, source, replacement, inferSource);
}

bool hasManyLiveUses(Value value) {
  unsigned count = 0;
  for (OpOperand &use : value.getUses())
    if (!isOpTriviallyDead(use.getOwner()) && ++count > 1)
      return true;
  return false;
}

void propagateEquivalentResultNames(
    Value source, Value replacement, TensorNameMergeMode mergeMode) {
  if (source == replacement)
    return;
  // Legacy clients also transfer names across representation-type changes.
  // Strict history merging requires the same endpoint frame; its clients
  // record conversions explicitly instead of copying an old typed history.
  if (mergeMode != TensorNameMergeMode::Legacy &&
      source.getType() != replacement.getType())
    return;
  auto incoming = getTensorNames(source);
  if (!hasRecords(incoming) && !hasUnknownBarrier(incoming))
    return;
  auto current = getTensorNames(replacement);
  if (current.getState() == TensorNameEntry::State::Invalid ||
      current.getState() == TensorNameEntry::State::NoOverride)
    return;
  if (!hasRecords(current) && !hasUnknownBarrier(current)) {
    // Preserve the existing final-cache transfer, including legacy provenance;
    // its full-model completeness is still checked by boundary consumers.
    (void)setTensorNames(replacement, incoming);
    return;
  }
  if (mergeMode == TensorNameMergeMode::Legacy) {
    // Keep the legacy shared/protected endpoint guard.
    if (hasRecords(current) && !hasUnknownBarrier(incoming) &&
        (hasManyLiveUses(replacement) ||
            llvm::any_of(current.getAlternatives(), [](ArrayAttr record) {
              TensorName name(record);
              return llvm::any_of(
                  name.getTransforms(), [](Transform *transform) {
                    return isa<MultiUseConflict>(transform);
                  });
            })))
      return;
    if (incoming.getAlternatives().size() == 1 && !incoming.hasUnknown() &&
        current.getAlternatives().size() == 1 && !current.hasUnknown()) {
      // Singleton-only inputs keep the established last-name transfer. A
      // pre-existing set instead reaches checked union below, retaining every
      // proven record without enabling first-list creation in shared users.
      (void)setTensorNames(replacement, incoming);
      return;
    }
  }
  // Whole-value replacement supplies endpoint equality. A valid partial view
  // or replication history still describes this entire SSA result; retaining
  // that history does not promote its smaller base name at a port.
  auto merged =
      mergeTensorNameEntries(incoming, current, replacement.getType());
  if (merged.getState() != TensorNameEntry::State::Invalid)
    (void)setTensorNames(replacement, merged);
}

} // namespace

void ResultNamesUpdater::notifyOperationReplaced(
    Operation *op, Operation *replacement) {
  notifyOperationReplaced(op, replacement->getResults());
}

void ResultNamesUpdater::notifyOperationReplaced(
    Operation *op, ValueRange replacements) {
  updateForReplacement(op, replacements);
}

void ResultNamesUpdater::updateForReplacement(
    Operation *op, ValueRange replacements) {
  if (op->getNumResults() != replacements.size())
    return;
  const auto mode = resolveTensorNameMergeMode(*op->getContext(), mergeMode);
  const bool recordedSource =
      isa<ONNXReshapeOp, ONNXTransposeOp>(op) ||
      (op->getNumResults() == 1 &&
          getSelectedConstantWhereOperand(op->getResult(0)));
  // Snapshot all original endpoints before any merge can replace a stored
  // frontier. Legacy can publish explicit OWN metadata without inference.
  for (auto [source, replacement] :
      llvm::zip_equal(op->getResults(), replacements))
    if (replacement)
      snapshotReplacementSourceNames(source, replacement,
          mode != TensorNameMergeMode::Legacy || recordedSource);
  if (mode == TensorNameMergeMode::Legacy && !recordedSource &&
      !op->getAttrOfType<ArrayAttr>("ResultNames"))
    return;
  SmallVector<Value> inferenceValues;
  for (auto [source, replacement] :
      llvm::zip_equal(op->getResults(), replacements)) {
    if (!replacement)
      continue;
    propagateEquivalentResultNames(source, replacement, mode);
    if (Operation *producer = replacement.getDefiningOp())
      llvm::append_range(inferenceValues, producer->getOperands());
  }
  inferReplacementOperandNames(inferenceValues);
}

class InferTensorNamesPass
    : public PassWrapper<InferTensorNamesPass, OperationPass<func::FuncOp>> {
public:
  StringRef getArgument() const override { return "onnx-infer-tensornames"; }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    func->walk([](Operation *op) {
      for (auto result : op->getResults())
        TensorName::infer(result);
    });
  }
};

std::unique_ptr<mlir::Pass> createInferTensorNames() {
  return std::make_unique<InferTensorNamesPass>();
}

// Canonicalizer that attaches a ResultNamesUpdater listener so that
// ResultNames attributes survive op replacements during canonicalization.
struct CanonicalizeWithResultNamesPass
    : public mlir::PassWrapper<CanonicalizeWithResultNamesPass,
          mlir::OperationPass<func::FuncOp>> {
  llvm::StringRef getArgument() const override {
    return "canonicalize-with-rn";
  }

  llvm::StringRef getDescription() const override {
    return "Canonicalizer pass that preserves ResultNames attributes";
  }

  void runOnOperation() override {
    auto *ctx = &getContext();
    mlir::RewritePatternSet patterns(ctx);
    for (auto *dialect : ctx->getLoadedDialects())
      dialect->getCanonicalizationPatterns(patterns);
    for (auto regOp : ctx->getRegisteredOperations())
      regOp.getCanonicalizationPatterns(patterns, ctx);

    if (isQDQDataMovementCanonicalizationEnabled())
      populateQDQDataMovementCanonicalizationPatterns(patterns);
    if (isPositiveAxisCanonicalizationEnabled())
      populateONNXPositiveAxisCanonicalizationPatterns(patterns);

    if (failed(onnx_mlir::applyPatternsGreedilyWithResultNames(
            getOperation(), std::move(patterns))))
      return signalPassFailure();
  }
};

std::unique_ptr<Pass> createCanonicalizeWithResultNamesPass() {
  return std::make_unique<CanonicalizeWithResultNamesPass>();
}

} // namespace onnx_mlir
