#include "mlir/IR/TypeUtilities.h"

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"

using namespace mlir;
using namespace onnx_mlir;

LogicalResult ONNXTensorScatterOp::verify() {
  if (getMode() != "linear" && getMode() != "circular")
    return emitOpError("mode must be 'linear' or 'circular'");
  if (getAxis() == 0)
    return emitOpError("axis cannot be the batch dimension");

  if (failed(verifyCompatibleShape(
          getPastCache().getType(), getPresentCache().getType())))
    return emitOpError("past and present cache shapes must match");

  const auto cache = dyn_cast<RankedTensorType>(getPastCache().getType());
  const auto update = dyn_cast<RankedTensorType>(getUpdate().getType());
  const auto indices = dyn_cast<RankedTensorType>(getWriteIndices().getType());
  if (indices && indices.getRank() != 1)
    return emitOpError("write_indices must have rank 1");

  const auto present = dyn_cast<RankedTensorType>(getPresentCache().getType());
  const RankedTensorType ranked = cache ? cache : (present ? present : update);
  if (!ranked)
    return success();

  const int64_t rank = ranked.getRank();
  const auto axis = normalizeONNXAxisValue(getAxis(), rank);
  if (!axis || *axis == 0)
    return emitOpError("axis must select a non-batch dimension");
  if (update && update.getRank() != rank)
    return emitOpError("cache and update must have the same rank");

  const auto dimSize = [](RankedTensorType type, int64_t dim) {
    return type ? type.getDimSize(dim) : ShapedType::kDynamic;
  };
  const auto cacheDimSize = [&](int64_t dim) {
    const int64_t size = dimSize(cache, dim);
    return ShapedType::isDynamic(size) ? dimSize(present, dim) : size;
  };
  for (int64_t dim = 0; dim < rank; ++dim) {
    const int64_t cacheSize = cacheDimSize(dim);
    const int64_t updateSize = dimSize(update, dim);
    if (ShapedType::isDynamic(cacheSize) || ShapedType::isDynamic(updateSize))
      continue;
    if (dim != *axis && cacheSize != updateSize)
      return emitOpError("cache and update must match outside axis");
    if (dim == *axis && updateSize > cacheSize)
      return emitOpError("update length must not exceed cache capacity");
  }

  int64_t batch = cacheDimSize(0);
  if (ShapedType::isDynamic(batch))
    batch = dimSize(update, 0);
  if (indices && !indices.isDynamicDim(0) && !ShapedType::isDynamic(batch) &&
      indices.getDimSize(0) != batch)
    return emitOpError("write_indices length must match the batch size");

  const int64_t capacity = cacheDimSize(*axis);
  const int64_t updateLength = dimSize(update, *axis);
  if (getMode() == "linear" && !ShapedType::isDynamic(capacity) &&
      !ShapedType::isDynamic(updateLength)) {
    const int64_t lastStart = capacity - updateLength;
    for (const int64_t index : valToVector(getWriteIndices()))
      if (index < 0 || index > lastStart)
        return emitOpError(
            "write index and update length exceed linear cache bounds");
  }
  return success();
}

LogicalResult ONNXTensorScatterOp::inferShapes(
    std::function<void(Region &)> /*doShapeInference*/) {
  return inferShapeForUnaryOps(getOperation());
}
