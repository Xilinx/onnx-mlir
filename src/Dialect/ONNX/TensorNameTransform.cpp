// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <algorithm>
#include <memory>
#include <mlir/IR/BuiltinTypes.h>
#include <utility>

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/TensorNameCast.hpp"
#include "src/Dialect/ONNX/TensorNameDetail.hpp"

using namespace mlir;

namespace onnx_mlir {

std::unique_ptr<Transform> fromAttr(ArrayAttr arrayAttr) {
  if (arrayAttr.size()) {
    if (auto transType = dyn_cast<StringAttr>(arrayAttr[0])) {
      if (transType == "Reshape")
        return std::make_unique<ReshapeTransform>(arrayAttr);
      else if (transType == "Transpose")
        return std::make_unique<TransposeTransform>(arrayAttr);
      else if (transType == "Pad")
        return std::make_unique<PadTransform>(arrayAttr);
      else if (transType == "Slice")
        return std::make_unique<SliceTransform>(arrayAttr);
      else if (transType == "Tile")
        return std::make_unique<TileTransform>(arrayAttr);
      else if (transType == "Dequantize")
        return std::make_unique<DequantizeTransform>(arrayAttr);
      else if (transType == "Quantize")
        return std::make_unique<QuantizeTransform>(arrayAttr);
      else if (transType == "Cast")
        return CastTransform::fromRecord(arrayAttr);
      else if (transType == "IntegerCast")
        return std::make_unique<IntegerCastTransform>(arrayAttr);
      else if (transType == "MultiUseConflict")
        return std::make_unique<MultiUseConflict>();
    }
  }
  return {};
}

std::unique_ptr<Transform> cloneTransform(const Transform &transform) {
  if (auto list = dyn_cast<ListTransform>(&transform)) {
    SmallVector<std::unique_ptr<Transform>> copies;
    for (const auto &child : list->transforms) {
      if (!child)
        return nullptr;
      auto copy = cloneTransform(*child);
      if (!copy)
        return nullptr;
      copies.push_back(std::move(copy));
    }
    return std::make_unique<ListTransform>(std::move(copies));
  }
  if (auto cast = dyn_cast<CastTransform>(&transform))
    return CastTransform::createForProvedCorrespondence(
        cast->getInputType(), cast->getOutputType(), cast->getPolicy());
  if (auto value = dyn_cast<ReshapeTransform>(&transform))
    return std::make_unique<ReshapeTransform>(*value);
  if (auto value = dyn_cast<TransposeTransform>(&transform))
    return std::make_unique<TransposeTransform>(*value);
  if (auto value = dyn_cast<PadTransform>(&transform))
    return std::make_unique<PadTransform>(*value);
  if (auto value = dyn_cast<SliceTransform>(&transform))
    return std::make_unique<SliceTransform>(*value);
  if (auto value = dyn_cast<TileTransform>(&transform))
    return std::make_unique<TileTransform>(*value);
  if (auto value = dyn_cast<QuantizeTransform>(&transform))
    return std::make_unique<QuantizeTransform>(*value);
  if (auto value = dyn_cast<DequantizeTransform>(&transform))
    return std::make_unique<DequantizeTransform>(*value);
  if (auto value = dyn_cast<IntegerCastTransform>(&transform))
    return std::make_unique<IntegerCastTransform>(*value);
  if (auto value = dyn_cast<MultiUseConflict>(&transform))
    return std::make_unique<MultiUseConflict>(*value);
  return nullptr;
}

SmallVector<int64_t> arrayToVector(ArrayAttr arrayAttr) {
  SmallVector<int64_t> vector;
  for (const APInt intVal : arrayAttr.getAsValueRange<IntegerAttr>())
    vector.push_back(intVal.getSExtValue());
  return vector;
}

ArrayAttr vecToAttr(MLIRContext *context, ArrayRef<int64_t> vector) {
  auto vecOfAttr =
      llvm::map_to_vector(vector, [context](int64_t v) -> Attribute {
        return IntegerAttr::get(IntegerType::get(context, 64), APInt(64, v));
      });
  return ArrayAttr::get(context, vecOfAttr);
}

std::unique_ptr<IntegerCastTransform> IntegerCastTransform::infer(
    Type inputType, Type outputType) {
  auto input = dyn_cast<RankedTensorType>(inputType);
  auto output = dyn_cast<RankedTensorType>(outputType);
  if (input && output && input.hasStaticShape() && output.hasStaticShape() &&
      input.getShape() == output.getShape() &&
      isExactIntegerCast(input.getElementType(), output.getElementType()))
    return std::make_unique<IntegerCastTransform>(
        input.getShape(), input.getElementType(), output.getElementType());
  return {};
}

IntegerCastTransform::IntegerCastTransform(
    ArrayRef<int64_t> shape, Type fromType, Type toType)
    : Transform(Kind::IntegerCast, shape, shape), fromType(fromType),
      toType(toType) {}

IntegerCastTransform::IntegerCastTransform(ArrayAttr attr)
    : IntegerCastTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          cast<TypeAttr>(attr[2]).getValue(),
          cast<TypeAttr>(attr[3]).getValue()) {}

Attribute IntegerCastTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(
      context, {StringAttr::get(context, "IntegerCast"),
                   vecToAttr(context, getInShape()), TypeAttr::get(fromType),
                   TypeAttr::get(toType)});
}

std::unique_ptr<Transform> IntegerCastTransform::invert() const {
  return std::make_unique<IntegerCastTransform>(getInShape(), toType, fromType);
}

// == Reshape == //

ReshapeTransform::ReshapeTransform(
    ArrayRef<int64_t> inShape, ArrayRef<int64_t> outShape)
    : Transform(Kind::Reshape, inShape, outShape) {}

ReshapeTransform::ReshapeTransform(ArrayAttr attr)
    : ReshapeTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          arrayToVector(cast<ArrayAttr>(attr[2]))) {}

Attribute ReshapeTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(
      context, {StringAttr::get(context, "Reshape"),
                   vecToAttr(context, inShape), vecToAttr(context, outShape)});
}

std::unique_ptr<Transform> ReshapeTransform::invert() const {
  return std::make_unique<ReshapeTransform>(outShape, inShape);
}

// == Transpose == //

TransposeTransform::TransposeTransform(ArrayRef<int64_t> inShape,
    ArrayRef<int64_t> perm, ArrayRef<int64_t> outShape)
    : Transform(Kind::Transpose, inShape, outShape), perm(perm) {}

TransposeTransform::TransposeTransform(ArrayAttr attr)
    : TransposeTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          arrayToVector(cast<ArrayAttr>(attr[2])),
          arrayToVector(cast<ArrayAttr>(attr[3]))) {}

Attribute TransposeTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(context, {
                                     StringAttr::get(context, "Transpose"),
                                     vecToAttr(context, inShape),
                                     vecToAttr(context, perm),
                                     vecToAttr(context, outShape),
                                 });
}

std::unique_ptr<Transform> TransposeTransform::invert() const {
  SmallVector<int64_t> invPerm(perm.size());
  for (const auto [i, p] : llvm::enumerate(perm))
    invPerm[p] = i;

  return std::make_unique<TransposeTransform>(outShape, invPerm, inShape);
}

// == Pad == //

PadTransform::PadTransform(ArrayRef<int64_t> inShape, ArrayRef<int64_t> starts,
    ArrayRef<int64_t> ends, ArrayRef<int64_t> axes, Attribute constant,
    ArrayRef<int64_t> outShape)
    : Transform(Kind::Pad, inShape, outShape), starts(starts), ends(ends),
      axes(axes), constant(constant) {}

PadTransform::PadTransform(ArrayAttr attr)
    : PadTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          arrayToVector(cast<ArrayAttr>(attr[2])),
          arrayToVector(cast<ArrayAttr>(attr[3])),
          arrayToVector(cast<ArrayAttr>(attr[4])), attr[5],
          arrayToVector(cast<ArrayAttr>(attr[6]))) {}

Attribute PadTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(
      context, {
                   StringAttr::get(context, "Pad"),
                   vecToAttr(context, inShape),
                   vecToAttr(context, starts),
                   vecToAttr(context, ends),
                   vecToAttr(context, axes),
                   constant ? constant : UnitAttr::get(context),
                   vecToAttr(context, outShape),
               });
}

std::unique_ptr<Transform> PadTransform::invert() const {
  SmallVector<int64_t> sliceEnds(ends.size());
  for (const auto &[ax, pe, se] : llvm::zip_equal(axes, ends, sliceEnds))
    se = outShape[ax] - pe;

  return std::make_unique<SliceTransform>(
      outShape, starts, sliceEnds, axes, inShape);
}

// == Slice == //

SliceTransform::SliceTransform(ArrayRef<int64_t> inShape,
    ArrayRef<int64_t> starts, ArrayRef<int64_t> ends, ArrayRef<int64_t> axes,
    ArrayRef<int64_t> outShape)
    : Transform(Kind::Slice, inShape, outShape), starts(starts), ends(ends),
      axes(axes) {}

SliceTransform::SliceTransform(ArrayAttr attr)
    : SliceTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          arrayToVector(cast<ArrayAttr>(attr[2])),
          arrayToVector(cast<ArrayAttr>(attr[3])),
          arrayToVector(cast<ArrayAttr>(attr[4])),
          arrayToVector(cast<ArrayAttr>(attr[5]))) {}

Attribute SliceTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(context, {
                                     StringAttr::get(context, "Slice"),
                                     vecToAttr(context, inShape),
                                     vecToAttr(context, starts),
                                     vecToAttr(context, ends),
                                     vecToAttr(context, axes),
                                     vecToAttr(context, outShape),
                                 });
}

std::unique_ptr<Transform> SliceTransform::invert() const {
  SmallVector<int64_t> padEnds(ends.size());
  for (const auto &[ax, se, pe] : llvm::zip_equal(axes, ends, padEnds))
    pe = inShape[ax] - se;

  return std::make_unique<PadTransform>(
      outShape, starts, padEnds, axes, Attribute(), inShape);
}

// == Tile == //

TileTransform::TileTransform(ArrayRef<int64_t> inShape,
    ArrayRef<int64_t> multiples, ArrayRef<int64_t> outShape)
    : Transform(Kind::Tile, inShape, outShape), multiples(multiples) {}

TileTransform::TileTransform(ArrayAttr attr)
    : TileTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          arrayToVector(cast<ArrayAttr>(attr[2])),
          arrayToVector(cast<ArrayAttr>(attr[3]))) {}

Attribute TileTransform::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(context, {
                                     StringAttr::get(context, "Tile"),
                                     vecToAttr(context, inShape),
                                     vecToAttr(context, multiples),
                                     vecToAttr(context, outShape),
                                 });
}

std::unique_ptr<Transform> TileTransform::invert() const {
  // The inverse of tiling is slicing back to the original shape.
  // Each dimension goes from outShape[i] back to inShape[i] starting at 0.
  SmallVector<int64_t> starts(inShape.size(), 0);
  SmallVector<int64_t> axes(inShape.size());
  std::iota(axes.begin(), axes.end(), 0);
  return std::make_unique<SliceTransform>(
      outShape, starts, SmallVector<int64_t>(inShape), axes, inShape);
}

// == QDQ == //

template <Transform::Kind QDQType>
QDQTransform<QDQType>::QDQTransform(mlir::ArrayRef<int64_t> shape, double scale,
    int64_t zeroPoint, mlir::Type scaleType, mlir::Type zpType,
    mlir::Type expressedType)
    : Transform(QDQType, shape, shape), scale(scale), zeroPoint(zeroPoint),
      scaleType(scaleType), zpType(zpType),
      expressedType(expressedType ? expressedType : scaleType) {}

template <Transform::Kind QDQType>
QDQTransform<QDQType>::QDQTransform(mlir::ArrayAttr attr)
    : QDQTransform(arrayToVector(cast<ArrayAttr>(attr[1])),
          cast<FloatAttr>(attr[2]).getValueAsDouble(),
          cast<IntegerAttr>(attr[3]).getInt(),
          cast<FloatAttr>(attr[2]).getType(),
          cast<IntegerAttr>(attr[3]).getType(),
          attr.size() == 5 ? cast<TypeAttr>(attr[4]).getValue() : Type{}) {}

template <Transform::Kind QDQType>
mlir::Attribute QDQTransform<QDQType>::toAttr(
    mlir::MLIRContext *context) const {
  StringRef transType = "Unknown";
  if constexpr (QDQType == Transform::Kind::Dequantize)
    transType = "Dequantize";
  else if constexpr (QDQType == Transform::Kind::Quantize)
    transType = "Quantize";
  SmallVector<Attribute> fields{StringAttr::get(context, transType),
      vecToAttr(context, inShape), FloatAttr::get(scaleType, scale),
      IntegerAttr::get(zpType, zeroPoint)};
  // Legacy records use the scale type for the expressed tensor as well.
  if (expressedType != scaleType)
    fields.push_back(TypeAttr::get(expressedType));
  return ArrayAttr::get(context, fields);
}

template <Transform::Kind QDQType>
std::unique_ptr<Transform> QDQTransform<QDQType>::invert() const {
  if constexpr (QDQType == Transform::Kind::Dequantize)
    return std::make_unique<QuantizeTransform>(
        inShape, scale, zeroPoint, scaleType, zpType, expressedType);
  else if constexpr (QDQType == Transform::Kind::Quantize)
    return std::make_unique<DequantizeTransform>(
        inShape, scale, zeroPoint, scaleType, zpType, expressedType);
  return nullptr;
}

template <Transform::Kind QDQType>
mlir::Type QDQTransform<QDQType>::getFromDType() const {
  if constexpr (QDQType == Transform::Kind::Dequantize)
    return zpType;
  else if constexpr (QDQType == Transform::Kind::Quantize)
    return expressedType;
  return nullptr;
}

template <Transform::Kind QDQType>
mlir::Type QDQTransform<QDQType>::getToDType() const {
  if constexpr (QDQType == Transform::Kind::Dequantize)
    return expressedType;
  else if constexpr (QDQType == Transform::Kind::Quantize)
    return zpType;
  return nullptr;
}

template class QDQTransform<Transform::Kind::Dequantize>;
template class QDQTransform<Transform::Kind::Quantize>;

// == List == //

ListTransform::ListTransform(
    SmallVector<std::unique_ptr<Transform>> &&transforms)
    : Transform(Kind::List, {}, {}), transforms(std::move(transforms)) {}

mlir::Attribute ListTransform::toAttr(MLIRContext * /*context*/) const {
  llvm_unreachable(
      "ListTransform should not be directly converted to attribute");
}

std::unique_ptr<Transform> ListTransform::invert() const {
  SmallVector<std::unique_ptr<Transform>> trans;
  for (const auto &transform : llvm::reverse(transforms)) {
    if (!transform)
      return nullptr;
    auto inverse = transform->invert();
    if (!inverse)
      return nullptr;
    trans.push_back(std::move(inverse));
  }
  return std::make_unique<ListTransform>(std::move(trans));
}

// == MultiUseConflict == //

MultiUseConflict::MultiUseConflict()
    : Transform(Kind::MultiUseConflict, {}, {}) {}

Attribute MultiUseConflict::toAttr(MLIRContext *context) const {
  return ArrayAttr::get(
      context, {StringAttr::get(context, "MultiUseConflict")});
}

std::unique_ptr<Transform> MultiUseConflict::invert() const {
  return std::make_unique<MultiUseConflict>();
}

namespace {

bool isIntegerArray(Attribute attr) {
  auto array = dyn_cast<ArrayAttr>(attr);
  return array && llvm::all_of(array, [](Attribute element) {
    auto integer = dyn_cast<IntegerAttr>(element);
    return integer && integer.getValue().isSignedIntN(64);
  });
}

} // namespace

// Check before invoking the legacy transform constructors, which use casts and
// positional indexing. Full coordinate/source validation belongs to the user.
bool tensor_name::isTransformRecord(Attribute attr) {
  auto record = dyn_cast<ArrayAttr>(attr);
  if (!record || record.empty())
    return false;
  auto kind = dyn_cast<StringAttr>(record[0]);
  if (!kind)
    return false;
  auto tag = kind.getValue();
  if (tag == "MultiUseConflict")
    return record.size() == 1;
  if (tag == "Cast")
    return CastTransform::isValidRecord(record);
  if (tag == "IntegerCast") {
    if (record.size() != 4 || !isIntegerArray(record[1]))
      return false;
    auto from = dyn_cast<TypeAttr>(record[2]);
    auto to = dyn_cast<TypeAttr>(record[3]);
    return from && to && isExactIntegerCast(from.getValue(), from.getValue()) &&
           isExactIntegerCast(to.getValue(), to.getValue());
  }
  if (tag == "Quantize" || tag == "Dequantize")
    return (record.size() == 4 || record.size() == 5) &&
           isIntegerArray(record[1]) && isa<FloatAttr>(record[2]) &&
           isa<IntegerAttr>(record[3]) &&
           cast<IntegerAttr>(record[3]).getValue().isSignedIntN(64) &&
           (record.size() == 4 ||
               (isa<TypeAttr>(record[4]) &&
                   isa<FloatType>(cast<TypeAttr>(record[4]).getValue())));
  unsigned count = tag == "Reshape"                      ? 3
                   : tag == "Transpose" || tag == "Tile" ? 4
                   : tag == "Slice"                      ? 6
                   : tag == "Pad"                        ? 7
                                                         : 0;
  if (!count || record.size() != count)
    return false;
  for (unsigned index = 1; index < count; ++index)
    if (!(tag == "Pad" && index == 5) && !isIntegerArray(record[index]))
      return false;
  return true;
}

} // namespace onnx_mlir
