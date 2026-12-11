#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"

#include "src/Dialect/ONNX/ElementsAttr/BType.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace onnx_mlir;

namespace {

Type getBitCastTarget(ONNXBitCastOp op) {
  const int64_t to = op.getTo();
  if (!llvm::isInt<32>(to))
    return {};
  const int dataType = static_cast<int>(to);
  if (!onnx::TensorProto_DataType_IsValid(dataType) ||
      dataType == onnx::TensorProto::FLOAT6E2M3 ||
      dataType == onnx::TensorProto::FLOAT6E3M2)
    return {};

  if (dataType == onnx::TensorProto::COMPLEX64 ||
      dataType == onnx::TensorProto::COMPLEX128) {
    Builder builder(op.getContext());
    return convertONNXTypeToMLIRType(
        builder, static_cast<onnx::TensorProto_DataType>(dataType));
  }
  return mlirTypeOfBType(btypeOfOnnxDataType(dataType), op.getContext());
}

unsigned getBitCastWidth(Type type) {
  if (const auto complex = dyn_cast<ComplexType>(type))
    return 2 * complex.getElementType().getIntOrFloatBitWidth();
  // ONNX stores each boolean as one byte.
  if (type.isInteger(1))
    return 8;
  return type.isIntOrFloat() ? type.getIntOrFloatBitWidth() : 0;
}

struct CanonicalizeBitCast : OpRewritePattern<ONNXBitCastOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(
      ONNXBitCastOp op, PatternRewriter &rewriter) const override {
    Value input = op.getInput();
    if (input.getType() != op.getOutput().getType())
      return failure();
    rewriter.replaceOp(op, input);
    return success();
  }
};

} // namespace

LogicalResult ONNXBitCastOp::verify() {
  const Type target = getBitCastTarget(*this);
  if (!target)
    return emitOpError(
        "'to' must name a supported non-string ONNX tensor element type");
  const Type input = getElementTypeOrSelf(getInput());
  if (getBitCastWidth(input) != getBitCastWidth(target))
    return emitOpError("input and target must have the same bit-width");
  if (getElementTypeOrSelf(getOutput()) != target)
    return emitOpError("output element type must match 'to'");
  return success();
}

std::vector<Type> ONNXBitCastOp::resultTypeInference() {
  Type target = getBitCastTarget(*this);
  // Give malformed nodes a tensor type so the verifier can diagnose 'to'.
  if (!target)
    target = getElementTypeOrSelf(getInput());
  return {UnrankedTensorType::get(target)};
}

LogicalResult ONNXBitCastOp::inferShapes(
    std::function<void(Region &)> /*doShapeInference*/) {
  return inferShapeForUnaryOps(getOperation(), getBitCastTarget(*this));
}

void ONNXBitCastOp::getCanonicalizationPatterns(
    RewritePatternSet &results, MLIRContext *context) {
  results.add<CanonicalizeBitCast>(context);
}
