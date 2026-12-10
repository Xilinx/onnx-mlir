#include "mlir/IR/TypeUtilities.h"

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace onnx_mlir;

namespace onnx_mlir {

template <>
LogicalResult ONNXSwiGLUOpShapeHelper::computeShape() {
  const Value gate = operands[0];
  const Value value = operands[1];
  if (!hasShapeAndRank(gate))
    return hasShapeAndRank(value) ? setOutputDimsFromOperand(value) : failure();
  if (!hasShapeAndRank(value))
    return setOutputDimsFromOperand(gate);

  DimsExpr dims, valueDims;
  createIE->getShapeAsDims(gate, dims);
  createIE->getShapeAsDims(value, valueDims);
  if (dims.size() != valueDims.size())
    return op->emitOpError("gate and value ranks must match");
  for (auto [dim, valueDim] : llvm::zip_equal(dims, valueDims)) {
    if (!valueDim.isLiteral())
      continue;
    if (dim.isLiteral() && dim.getLiteral() != valueDim.getLiteral())
      return op->emitOpError("gate and value dimensions must match");
    dim = valueDim;
  }
  setOutputDims(dims);
  return success();
}

template struct ONNXNonSpecificOpShapeHelper<ONNXSwiGLUOp>;

} // namespace onnx_mlir

LogicalResult ONNXSwiGLUOp::inferShapes(
    std::function<void(Region &)> /*doShapeInference*/) {
  if (!hasShapeAndRank(getA()) && !hasShapeAndRank(getB()))
    return success();
  ONNXSwiGLUOpShapeHelper helper(getOperation(), {});
  return helper.computeShapeAndUpdateType(getElementTypeOrSelf(getA()));
}
