#include "mlir/IR/TypeUtilities.h"

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace onnx_mlir;

namespace {

// Refine a shared dimension and reject conflicting static sizes.
LogicalResult mergeDimension(IndexExpr &dim, const IndexExpr &incoming) {
  if (dim.isLiteral() && incoming.isLiteral())
    return success(dim.getLiteral() == incoming.getLiteral());
  if (incoming.isLiteral() ||
      (dim.isQuestionmark() &&
          (!incoming.isQuestionmark() ||
              !QuestionmarkIndexExpr(dim).specificQuestionmark())))
    dim = incoming;
  return success();
}

// Merge ranked tensor dimensions into the shared shape constraints.
LogicalResult mergeTensorShape(Operation *op, IndexExprBuilder &builder,
    Value tensor, StringRef name, ArrayRef<IndexExpr *> expected) {
  const auto type = dyn_cast<RankedTensorType>(tensor.getType());
  if (!type)
    return success();
  if (type.getRank() != static_cast<int64_t>(expected.size()))
    return op->emitOpError() << name << " must have rank " << expected.size();

  const bool isResult = tensor.getDefiningOp() == op;
  for (auto [i, dim] : llvm::enumerate(expected)) {
    if (isResult && type.isDynamicDim(i))
      continue;
    const IndexExpr incoming =
        isResult ? IndexExpr(LitIE(type.getDimSize(i)))
                 : IndexExpr(DimIE(builder.getShapeAsDim(tensor, i)));
    if (failed(mergeDimension(*dim, incoming)))
      return op->emitOpError() << name << " dimension " << i
                               << " is incompatible with other tensors";
  }
  return success();
}

// Check packed-width divisibility and merge the inferred per-head size.
LogicalResult mergeHeadSize(Operation *op, StringRef name,
    const IndexExpr &packed, int64_t heads, IndexExpr &size) {
  if (packed.isLiteral() && packed.getLiteral() % heads != 0)
    return op->emitOpError()
           << name << " size must be divisible by its head count";
  if (failed(mergeDimension(size, packed.floorDiv(heads))))
    return op->emitOpError()
           << name << " per-head size is incompatible with other tensors";
  return success();
}

// Use the past state's element type when present and the query's otherwise.
Type getStateElementType(ONNXLinearAttentionOp op) {
  return getElementTypeOrSelf(
      isNoneValue(op.getPastState()) ? op.getQuery() : op.getPastState());
}

} // namespace

namespace onnx_mlir {

template <>
LogicalResult ONNXCausalConvWithStateOpShapeHelper::computeShape() {
  IndexExpr batch = QuestionmarkIndexExpr(false);
  IndexExpr channels = QuestionmarkIndexExpr(false);
  IndexExpr length = QuestionmarkIndexExpr(false);
  IndexExpr one = LitIE(1);
  IndexExpr kernel = QuestionmarkIndexExpr(false);
  IndexExpr stateLength = QuestionmarkIndexExpr(false);
  if (failed(mergeTensorShape(
          op, *createIE, operands[0], "input", {&batch, &channels, &length})) ||
      failed(mergeTensorShape(
          op, *createIE, operands[1], "weight", {&channels, &one, &kernel})) ||
      failed(
          mergeTensorShape(op, *createIE, operands[2], "bias", {&channels})) ||
      failed(mergeTensorShape(op, *createIE, operands[3], "past_state",
          {&batch, &channels, &stateLength})) ||
      failed(mergeTensorShape(op, *createIE, getOutput(0), "output",
          {&batch, &channels, &length})) ||
      failed(mergeTensorShape(op, *createIE, getOutput(1), "present_state",
          {&batch, &channels, &stateLength})))
    return failure();

  if (kernel.isLiteral() && kernel.getLiteral() < 1)
    return op->emitOpError("kernel size must be positive");
  if (failed(mergeDimension(stateLength, kernel - 1)))
    return op->emitOpError("past_state length must be kernel size minus one");

  setOutputDims({batch, channels, length}, 0);
  setOutputDims({batch, channels, stateLength}, 1);
  return success();
}

template <>
LogicalResult ONNXLinearAttentionOpShapeHelper::computeShape() {
  auto attention = cast<ONNXLinearAttentionOp>(op);
  const int64_t qHeads = attention.getQNumHeads();
  const int64_t kvHeads = attention.getKvNumHeads();
  if (qHeads <= 0 || kvHeads <= 0 || qHeads % kvHeads != 0)
    return op->emitOpError(
        "q_num_heads must be a positive multiple of positive kv_num_heads");
  IndexExpr batch = QuestionmarkIndexExpr(false);
  IndexExpr length = QuestionmarkIndexExpr(false);
  IndexExpr query = QuestionmarkIndexExpr(false);
  IndexExpr key = QuestionmarkIndexExpr(false);
  IndexExpr value = QuestionmarkIndexExpr(false);
  IndexExpr decay = QuestionmarkIndexExpr(false);
  IndexExpr beta = QuestionmarkIndexExpr(false);
  IndexExpr packedOutput = QuestionmarkIndexExpr(false);
  IndexExpr stateHeads = LitIE(kvHeads);
  IndexExpr keySize = QuestionmarkIndexExpr(false);
  IndexExpr valueSize = QuestionmarkIndexExpr(false);

  if (failed(mergeTensorShape(
          op, *createIE, operands[0], "query", {&batch, &length, &query})) ||
      failed(mergeTensorShape(
          op, *createIE, operands[1], "key", {&batch, &length, &key})) ||
      failed(mergeTensorShape(
          op, *createIE, operands[2], "value", {&batch, &length, &value})) ||
      failed(mergeTensorShape(op, *createIE, operands[3], "past_state",
          {&batch, &stateHeads, &keySize, &valueSize})) ||
      failed(mergeTensorShape(
          op, *createIE, operands[4], "decay", {&batch, &length, &decay})) ||
      failed(mergeTensorShape(
          op, *createIE, operands[5], "beta", {&batch, &length, &beta})) ||
      failed(mergeTensorShape(op, *createIE, getOutput(0), "output",
          {&batch, &length, &packedOutput})) ||
      failed(mergeTensorShape(op, *createIE, getOutput(1), "present_state",
          {&batch, &stateHeads, &keySize, &valueSize})) ||
      failed(mergeHeadSize(op, "packed query", query, qHeads, keySize)) ||
      failed(mergeHeadSize(op, "packed key", key, kvHeads, keySize)) ||
      failed(mergeHeadSize(op, "packed value", value, kvHeads, valueSize)) ||
      failed(
          mergeHeadSize(op, "packed output", packedOutput, qHeads, valueSize)))
    return failure();

  if (decay.isLiteral() && decay.getLiteral() != kvHeads &&
      (decay.getLiteral() % kvHeads != 0 ||
          (keySize.isLiteral() &&
              decay.getLiteral() / kvHeads != keySize.getLiteral())))
    return op->emitOpError("decay last dimension must be kv_num_heads or "
                           "kv_num_heads times the key head size");
  if (beta.isLiteral() && beta.getLiteral() != 1 &&
      beta.getLiteral() != kvHeads)
    return op->emitOpError("beta last dimension must be 1 or kv_num_heads");

  setOutputDims({batch, length, valueSize * qHeads}, 0);
  setOutputDims({batch, stateHeads, keySize, valueSize}, 1);
  return success();
}

template struct ONNXNonSpecificOpShapeHelper<ONNXCausalConvWithStateOp>;
template struct ONNXNonSpecificOpShapeHelper<ONNXLinearAttentionOp>;

} // namespace onnx_mlir

LogicalResult ONNXCausalConvWithStateOp::verify() {
  const StringRef activation = getActivation();
  if (activation != "none" && activation != "silu" && activation != "swish")
    return emitOpError("activation must be 'none', 'silu', or 'swish'");

  ONNXCausalConvWithStateOpShapeHelper helper(getOperation(), {});
  return helper.computeShape();
}

LogicalResult ONNXCausalConvWithStateOp::inferShapes(
    std::function<void(Region &)> /*doShapeInference*/) {
  ONNXCausalConvWithStateOpShapeHelper helper(getOperation(), {});
  return helper.computeShapeAndUpdateType(getElementTypeOrSelf(getInput()));
}

LogicalResult ONNXLinearAttentionOp::verify() {
  const StringRef rule = getUpdateRule();
  if (rule != "linear" && rule != "gated" && rule != "delta" &&
      rule != "gated_delta")
    return emitOpError(
        "update_rule must be 'linear', 'gated', 'delta', or 'gated_delta'");

  const bool needsDecay = rule == "gated" || rule == "gated_delta";
  const bool needsBeta = rule == "delta" || rule == "gated_delta";
  if (needsDecay == isNoneValue(getDecay()))
    return emitOpError() << "update_rule '" << rule << "' "
                         << (needsDecay ? "requires" : "forbids") << " decay";
  if (needsBeta == isNoneValue(getBeta()))
    return emitOpError() << "update_rule '" << rule << "' "
                         << (needsBeta ? "requires" : "forbids") << " beta";

  ONNXLinearAttentionOpShapeHelper helper(getOperation(), {});
  return helper.computeShape();
}

std::vector<Type> ONNXLinearAttentionOp::resultTypeInference() {
  return {UnrankedTensorType::get(getElementTypeOrSelf(getQuery())),
      UnrankedTensorType::get(getStateElementType(*this))};
}

LogicalResult ONNXLinearAttentionOp::inferShapes(
    std::function<void(Region &)> /*doShapeInference*/) {
  ONNXLinearAttentionOpShapeHelper helper(getOperation(), {});
  return helper.computeShapeAndUpdateTypes(
      {getElementTypeOrSelf(getQuery()), getStateElementType(*this)});
}
