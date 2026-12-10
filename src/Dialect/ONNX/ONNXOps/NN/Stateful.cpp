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

template struct ONNXNonSpecificOpShapeHelper<ONNXCausalConvWithStateOp>;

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
