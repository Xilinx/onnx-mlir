// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <algorithm>
#include <memory>
#include <mlir/Interfaces/SideEffectInterfaces.h>
#include <numeric>
#include <utility>

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/TensorNameCast.hpp"

using namespace mlir;

namespace onnx_mlir {

std::unique_ptr<Transform> fromOp(Operation *op) {
  if (op && isa<ONNXCastOp, XFECastOp>(op))
    return CastTransform::fromActualOp(op);
  if (auto nameInf = dyn_cast_if_present<mlir::TensorNameInference>(op))
    return nameInf.inferTensorNameTransform();
  return {};
}

SmallVector<int64_t> denseToVector(DenseIntElementsAttr denseAttr) {
  if (denseAttr.isSplat()) {
    SmallVector<int64_t> vector(denseAttr.getNumElements());
    for (int64_t &v : vector)
      v = denseAttr.getSplatValue<int64_t>();
    return vector;
  }
  return SmallVector<int64_t>(denseAttr.getValues<int64_t>());
}

SmallVector<int64_t> axesToVector(Value val, size_t rank) {
  if (isa<NoneType>(val.getType())) {
    SmallVector<int64_t> axes(rank);
    std::iota(axes.begin(), axes.end(), 0);
    return axes;
  } else {
    SmallVector<int64_t> axes = valToVector(val);
    for (int64_t &ax : axes)
      if (ax < 0 && rank > 0)
        ax += rank;
    return axes;
  }
}

static TensorNameEntry retainUnknownPeer(const TensorNameEntry &original,
    const TensorNameEntry &inferred, MLIRContext *context) {
  if (!original.hasUnknown() || original.isLegacyEmptyResult() ||
      inferred.getState() == TensorNameEntry::State::Invalid)
    return inferred;
  SmallVector<Attribute> records;
  llvm::append_range(records, inferred.getAlternatives());
  records.push_back(TensorNameEntry::explicitUnknown().toAttr(context));
  return TensorNameEntry::parse(ArrayAttr::get(context, records));
}

TensorNameEntry getRecordedTensorNames(Value value) {
  auto names = getTensorNames(value);
  if (names.getState() == TensorNameEntry::State::Invalid ||
      names.getState() == TensorNameEntry::State::NoOverride ||
      !names.getAlternatives().empty())
    return names;
  Operation *view = value.getDefiningOp();
  if (!view || view->getNumOperands() == 0 || view->getNumResults() != 1 ||
      view->getResult(0) != value)
    return names;
  std::unique_ptr<Transform> transform;
  if (auto model = dyn_cast<mlir::TensorNameInference>(view))
    transform = model.inferTensorNameTransformFromMetadata();
  // Keep the established queries available without external-model setup.
  if (!transform) {
    if (isa<ONNXCastOp, XFECastOp>(view))
      transform = fromOp(view);
    else if (isa<ONNXReshapeOp>(view))
      transform = ReshapeOpTensorNameInference().inferTensorNameTransform(view);
    else if (auto transpose = dyn_cast<ONNXTransposeOp>(view))
      if (transpose.getPermAttr())
        transform =
            TransposeOpTensorNameInference().inferTensorNameTransform(view);
  }
  if (!transform)
    return names;
  auto inputNames = getRecordedTensorNames(view->getOperand(0));
  if (inputNames.getState() == TensorNameEntry::State::Invalid)
    return inputNames;
  if (inputNames.getAlternatives().empty())
    return names.hasUnknown() && !names.isLegacyEmptyResult() ? names
                                                              : inputNames;
  // This is forward composition, independent of any inverse or plain Name
  // eligibility. The model supplies the actual operation's correspondence.
  auto inferred = validateRecordedTensorNameEntry(
      inputNames.appendTransform(*transform, value.getContext()),
      value.getType());
  return retainUnknownPeer(names, inferred, value.getContext());
}

namespace {

bool hasRecordedNames(const TensorNameEntry &entry) {
  return !entry.getAlternatives().empty();
}

bool isNameInferenceFrontier(const TensorNameEntry &entry) {
  return !entry.getAlternatives().empty() ||
         entry.getState() == TensorNameEntry::State::NoOverride ||
         entry.blocksSingleNameFallback(/*allowEmptyResultName=*/true);
}

Operation *findInferenceUse(Value value) {
  if (value.hasOneUse())
    return *value.user_begin();
  // Preserve the existing rewrite-window policy: a dead old view can coexist
  // with its replacement before the greedy driver removes it.
  if (std::distance(value.use_begin(), value.use_end()) == 2)
    for (Operation *user : value.getUsers())
      if (isOpTriviallyDead(user))
        return user;
  return nullptr;
}

} // namespace

TensorNameEntry inferTensorNamesWithUse(Value value) {
  auto entry = getTensorNames(value);
  if (isNameInferenceFrontier(entry))
    return entry;
  Operation *op = findInferenceUse(value);
  if (!op || op->getNumOperands() == 0 || op->getOperand(0) != value ||
      op->getNumResults() != 1)
    return entry;
  auto transform = fromOp(op);
  if (!transform)
    return entry;
  auto inverse = transform->invert();
  if (!inverse)
    return entry;
  auto inferred = inferTensorNamesWithUse(op->getResult(0));
  if (!hasRecordedNames(inferred))
    return retainUnknownPeer(entry, inferred, value.getContext());
  inferred = inferred.appendTransform(*inverse, value.getContext());
  inferred = retainUnknownPeer(entry, inferred, value.getContext());
  if (inferred.getState() != TensorNameEntry::State::Invalid)
    (void)setTensorNames(value, inferred);
  return inferred;
}

TensorNameEntry inferTensorNamesWithDef(Value value) {
  auto entry = getTensorNames(value);
  if (isNameInferenceFrontier(entry))
    return entry;
  Operation *op = value.getDefiningOp();
  if (!op || op->getNumOperands() == 0 || op->getNumResults() != 1 ||
      op->getResult(0) != value)
    return entry;
  auto transform = fromOp(op);
  if (!transform)
    return entry;
  // Actual casts transport input-value histories, including lossy conversions.
  const bool typedCast =
      isa<IntegerCastTransform, CastTransform>(transform.get());
  auto inferred = typedCast ? getRecordedTensorNames(op->getOperand(0))
                            : inferTensorNamesWithDef(op->getOperand(0));
  if (!hasRecordedNames(inferred)) {
    if (typedCast &&
        (inferred.hasUnknown() ||
            inferred.getState() == TensorNameEntry::State::Invalid))
      (void)setTensorNames(value, TensorNameEntry::explicitUnknown());
    return retainUnknownPeer(entry, inferred, value.getContext());
  }
  inferred = inferred.appendTransform(*transform, value.getContext());
  inferred = retainUnknownPeer(entry, inferred, value.getContext());
  if (inferred.getState() != TensorNameEntry::State::Invalid)
    (void)setTensorNames(value, inferred);
  return inferred;
}

TensorNameEntry inferTensorNames(Value value) {
  auto entry = inferTensorNamesWithUse(value);
  if (hasRecordedNames(entry) || getTensorNames(value).blocksSingleNameFallback(
                                     /*allowEmptyResultName=*/true))
    return entry;
  // A computed use-chain mismatch may still have a valid defining source;
  // explicit metadata frontiers above are never bypassed.
  return inferTensorNamesWithDef(value);
}

TensorName TensorName::infer(Value value) {
  return inferTensorNames(value).getUniqueName();
}

TensorName TensorName::inferWithUse(Value value) {
  return inferTensorNamesWithUse(value).getUniqueName();
}

TensorName TensorName::inferWithDef(Value value) {
  return inferTensorNamesWithDef(value).getUniqueName();
}

// == OpInterface == //

std::unique_ptr<Transform>
ReshapeOpTensorNameInference::inferTensorNameTransform(
    mlir::Operation *op) const {
  auto reshapeOp = cast<ONNXReshapeOp>(op);

  // Validate if shapes are static
  auto inType = dyn_cast<RankedTensorType>(reshapeOp.getOperand(0).getType());
  auto outType = dyn_cast<RankedTensorType>(reshapeOp.getResult().getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape())
    return nullptr;

  return std::make_unique<ReshapeTransform>(
      inType.getShape(), outType.getShape());
}

std::unique_ptr<Transform>
TransposeOpTensorNameInference::inferTensorNameTransform(
    mlir::Operation *op) const {
  auto transposeOp = cast<ONNXTransposeOp>(op);

  // Validate if shapes are static
  auto inType = dyn_cast<RankedTensorType>(transposeOp.getOperand().getType());
  auto outType = dyn_cast<RankedTensorType>(transposeOp.getResult().getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape())
    return nullptr;

  auto perm = arrayToVector(transposeOp.getPermAttr());

  return std::make_unique<TransposeTransform>(
      inType.getShape(), perm, outType.getShape());
}

std::unique_ptr<Transform> PadOpTensorNameInference::inferTensorNameTransform(
    mlir::Operation *op) const {
  auto padOp = cast<ONNXPadOp>(op);

  // Validate if shapes are static
  auto inType = dyn_cast<RankedTensorType>(padOp.getOperand(0).getType());
  auto outType = dyn_cast<RankedTensorType>(padOp.getResult().getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape())
    return nullptr;

  // Only mode = "constant" is supported
  if (padOp.getMode() != "constant")
    return nullptr;
  // An absent constant_value pads with zero.
  Attribute constant;
  if (isNoneValue(padOp.getConstantValue()))
    constant =
        Builder(op->getContext())
            .getZeroAttr(RankedTensorType::get({}, inType.getElementType()));
  else
    constant = getDenseOrDisposableConstLikeElements(padOp.getConstantValue());
  if (!constant)
    return nullptr;

  // Validate if pads is constant
  auto pads = valToVector(padOp.getPads());
  if (pads.size() == 0)
    return nullptr;

  auto splitAt = pads.size() / 2;
  auto starts = SmallVector<int64_t>(pads.begin(), pads.begin() + splitAt);
  auto ends = SmallVector<int64_t>(pads.begin() + splitAt, pads.end());
  auto axes = axesToVector(padOp.getAxes(), inType.getRank());

  return std::make_unique<PadTransform>(
      inType.getShape(), starts, ends, axes, constant, outType.getShape());
}

std::unique_ptr<Transform> SliceOpTensorNameInference::inferTensorNameTransform(
    mlir::Operation *op) const {
  auto sliceOp = cast<ONNXSliceOp>(op);

  // Validate if shapes are static
  auto inType = dyn_cast<RankedTensorType>(sliceOp.getOperand(0).getType());
  auto outType = dyn_cast<RankedTensorType>(sliceOp.getResult().getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape())
    return nullptr;

  // Validate if starts & ends are constant and steps is always 1
  auto starts = valToVector(sliceOp.getStarts());
  auto ends = valToVector(sliceOp.getEnds());
  auto steps = valToVector(sliceOp.getSteps());
  if (starts.size() == 0 || ends.size() == 0 || starts.size() != ends.size() ||
      (!steps.empty() && steps.size() != starts.size()) ||
      llvm::any_of(steps, [](int64_t s) { return s != 1; }))
    return nullptr;

  auto inShape = inType.getShape();
  SmallVector<int64_t> axes;
  if (isNoneValue(sliceOp.getAxes())) {
    // Slice defaults to the first starts.size() axes, not every input axis.
    axes.resize(starts.size());
    std::iota(axes.begin(), axes.end(), 0);
  } else {
    axes = axesToVector(sliceOp.getAxes(), inShape.size());
  }
  if (axes.size() != starts.size())
    return nullptr;
  SmallVector<bool> seen(inShape.size(), false);
  for (int64_t axis : axes) {
    if (axis < 0 || axis >= static_cast<int64_t>(inShape.size()) || seen[axis])
      return nullptr;
    seen[axis] = true;
  }

  // Clip end values
  for (const auto &[ax, en] : llvm::zip_equal(axes, ends))
    en = std::min(en, inShape[ax]);

  return std::make_unique<SliceTransform>(
      inShape, starts, ends, axes, outType.getShape());
}

std::unique_ptr<Transform> TileOpTensorNameInference::inferTensorNameTransform(
    mlir::Operation *op) const {
  auto tileOp = cast<ONNXTileOp>(op);

  auto inType = dyn_cast<RankedTensorType>(tileOp.getOperand(0).getType());
  auto outType = dyn_cast<RankedTensorType>(tileOp.getResult().getType());
  if (!inType || !outType || !inType.hasStaticShape() ||
      !outType.hasStaticShape())
    return nullptr;

  auto multiples = valToVector(tileOp.getRepeats());
  if (multiples.empty())
    return nullptr;

  return std::make_unique<TileTransform>(
      inType.getShape(), multiples, outType.getShape());
}

namespace {

// Only already resident literal controls are admitted. Never ask the constant
// loader to materialize an initializer merely to describe provenance.
bool hasRecordedIntegerControl(Value value, bool optional = false) {
  if (isNoneValue(value))
    return optional;
  auto constant = value.getDefiningOp<ONNXConstantOp>();
  auto literal = constant
                     ? constant->getAttrOfType<DenseIntElementsAttr>("value")
                     : DenseIntElementsAttr{};
  return literal && literal.getType().getRank() == 1 &&
         cast<IntegerType>(literal.getElementType()).getWidth() <= 64;
}

} // namespace

std::unique_ptr<Transform>
ReshapeOpTensorNameInference::inferTensorNameTransformFromMetadata(
    Operation *op) const {
  return inferTensorNameTransform(op);
}

std::unique_ptr<Transform>
TransposeOpTensorNameInference::inferTensorNameTransformFromMetadata(
    Operation *op) const {
  auto transpose = cast<ONNXTransposeOp>(op);
  if (transpose.getPermAttr())
    return inferTensorNameTransform(op);
  auto input = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto output = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!input || !output || !input.hasStaticShape() || !output.hasStaticShape())
    return nullptr;
  SmallVector<int64_t> permutation;
  for (int64_t axis = input.getRank(); axis > 0; --axis)
    permutation.push_back(axis - 1);
  return std::make_unique<TransposeTransform>(
      input.getShape(), permutation, output.getShape());
}

std::unique_ptr<Transform>
PadOpTensorNameInference::inferTensorNameTransformFromMetadata(
    Operation *op) const {
  auto pad = cast<ONNXPadOp>(op);
  if (!hasRecordedIntegerControl(pad.getPads()) ||
      !hasRecordedIntegerControl(pad.getAxes(), true))
    return nullptr;
  if (!isNoneValue(pad.getConstantValue())) {
    auto constant = pad.getConstantValue().getDefiningOp<ONNXConstantOp>();
    auto literal = constant
                       ? constant->getAttrOfType<DenseElementsAttr>("value")
                       : DenseElementsAttr{};
    if (!literal || literal.getNumElements() != 1)
      return nullptr;
  }
  return inferTensorNameTransform(op);
}

std::unique_ptr<Transform>
SliceOpTensorNameInference::inferTensorNameTransformFromMetadata(
    Operation *op) const {
  auto slice = cast<ONNXSliceOp>(op);
  if (!hasRecordedIntegerControl(slice.getStarts()) ||
      !hasRecordedIntegerControl(slice.getEnds()) ||
      !hasRecordedIntegerControl(slice.getAxes(), true) ||
      !hasRecordedIntegerControl(slice.getSteps(), true))
    return nullptr;
  return inferTensorNameTransform(op);
}

std::unique_ptr<Transform>
TileOpTensorNameInference::inferTensorNameTransformFromMetadata(
    Operation *op) const {
  auto tile = cast<ONNXTileOp>(op);
  if (!hasRecordedIntegerControl(tile.getRepeats()))
    return nullptr;
  return inferTensorNameTransform(op);
}

namespace {
template <typename Op>
struct CastNameInference final
    : mlir::TensorNameInference::ExternalModel<CastNameInference<Op>, Op> {
  std::unique_ptr<Transform> inferTensorNameTransform(Operation *op) const {
    return CastTransform::fromActualOp(op);
  }
  std::unique_ptr<Transform> inferTensorNameTransformFromMetadata(
      Operation *op) const {
    return CastTransform::fromActualOp(op);
  }
};
} // namespace

void registerTensorNameInferenceExternalModels(
    mlir::DialectRegistry &registry) {
  registry.addExtension<ONNXDialect>(
      +[](MLIRContext *ctx, ONNXDialect * /*dialect*/) {
        ONNXTransposeOp::attachInterface<TransposeOpTensorNameInference>(*ctx);
        ONNXReshapeOp::attachInterface<ReshapeOpTensorNameInference>(*ctx);
        ONNXPadOp::attachInterface<PadOpTensorNameInference>(*ctx);
        ONNXSliceOp::attachInterface<SliceOpTensorNameInference>(*ctx);
        ONNXTileOp::attachInterface<TileOpTensorNameInference>(*ctx);
        ONNXCastOp::attachInterface<CastNameInference<ONNXCastOp>>(*ctx);
        XFECastOp::attachInterface<CastNameInference<XFECastOp>>(*ctx);
      });
}

} // namespace onnx_mlir
