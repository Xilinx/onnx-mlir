// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <algorithm>
#include <limits>
#include <llvm/ADT/StringSwitch.h>
#include <memory>
#include <mlir/IR/BuiltinTypes.h>
#include <optional>
#include <utility>

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/TensorNameCast.hpp"
#include "src/Dialect/ONNX/TensorNameDetail.hpp"

using namespace mlir;

namespace onnx_mlir {

namespace {

std::optional<int64_t> checkedShapeSum(int64_t left, int64_t right) {
  if ((right > 0 && left > std::numeric_limits<int64_t>::max() - right) ||
      (right < 0 && left < std::numeric_limits<int64_t>::min() - right))
    return std::nullopt;
  return left + right;
}

int64_t clipSliceBound(int64_t bound, int64_t size) {
  return std::clamp(bound < 0 ? bound + size : bound, int64_t{0}, size);
}

// Pad and unit-step Slice have the same axis and shape constraints.
template <typename ComputeExtent>
bool hasValidAxisMapping(ArrayRef<int64_t> input, ArrayRef<int64_t> output,
    ArrayRef<int64_t> axes, ArrayRef<int64_t> starts, ArrayRef<int64_t> ends,
    ComputeExtent computeExtent) {
  if (input.size() != output.size() || axes.size() != starts.size() ||
      axes.size() != ends.size())
    return false;
  SmallVector<int64_t> expected(input);
  SmallVector<bool> seen(input.size(), false);
  for (auto [axis, start, end] : llvm::zip_equal(axes, starts, ends)) {
    if (axis < 0 || static_cast<size_t>(axis) >= input.size() || seen[axis])
      return false;
    seen[axis] = true;
    auto size = computeExtent(input[axis], start, end);
    if (!size || *size < 0)
      return false;
    expected[axis] = *size;
  }
  return ArrayRef<int64_t>(expected) == output;
}

} // namespace

std::optional<int64_t> tensor_name::checkedShapeProduct(
    ArrayRef<int64_t> shape) {
  int64_t product = 1;
  for (int64_t dimension : shape) {
    if (dimension < 0 ||
        (dimension &&
            product > std::numeric_limits<int64_t>::max() / dimension))
      return std::nullopt;
    product *= dimension;
  }
  return product;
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

bool ReshapeTransform::isValidStaticMapping() const {
  auto input = tensor_name::checkedShapeProduct(getInShape());
  auto output = tensor_name::checkedShapeProduct(getOutShape());
  return input && output && input == output;
}

bool ReshapeTransform::isIdentity() const {
  return getInShape() == getOutShape();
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

TransposeTransform TransposeTransform::compose(
    const TransposeTransform &next) const {
  assert(getOutShape() == next.getInShape() && "incompatible transpose shapes");
  SmallVector<int64_t> composed;
  for (int64_t axis : next.getPerm())
    composed.push_back(perm[axis]);
  return TransposeTransform(getInShape(), composed, next.getOutShape());
}

bool TransposeTransform::isValidStaticMapping() const {
  auto input = getInShape();
  auto output = getOutShape();
  if (perm.size() != input.size() || input.size() != output.size())
    return false;
  SmallVector<bool> seen(input.size(), false);
  for (auto [axis, source] : llvm::enumerate(perm)) {
    if (source < 0 || static_cast<size_t>(source) >= input.size() ||
        seen[source] || output[axis] != input[source])
      return false;
    seen[source] = true;
  }
  return true;
}

bool TransposeTransform::preservesElementOrder() const {
  int64_t previousAxis = -1;
  for (int64_t axis : perm) {
    if (getInShape()[axis] == 1)
      continue;
    if (axis < previousAxis)
      return false;
    previousAxis = axis;
  }
  return true;
}

bool TransposeTransform::isIdentity() const {
  return getInShape() == getOutShape() && preservesElementOrder();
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

bool PadTransform::isValidStaticMapping() const {
  return hasValidAxisMapping(getInShape(), getOutShape(), axes, starts, ends,
      [](int64_t size, int64_t start, int64_t end) -> std::optional<int64_t> {
        auto extended = checkedShapeSum(size, start);
        return extended ? checkedShapeSum(*extended, end) : std::nullopt;
      });
}

bool PadTransform::isIdentity() const {
  auto isZero = [](int64_t n) { return n == 0; };
  return getInShape() == getOutShape() && llvm::all_of(starts, isZero) &&
         llvm::all_of(ends, isZero);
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

bool SliceTransform::isValidStaticMapping() const {
  return hasValidAxisMapping(getInShape(), getOutShape(), axes, starts, ends,
      [](int64_t size, int64_t start, int64_t end) -> std::optional<int64_t> {
        return std::max(clipSliceBound(end, size) - clipSliceBound(start, size),
            int64_t{0});
      });
}

bool SliceTransform::isIdentity() const {
  auto shape = getInShape();
  if (shape != getOutShape())
    return false;
  for (auto [axis, start, end] : llvm::zip_equal(axes, starts, ends))
    if (clipSliceBound(start, shape[axis]) != 0 ||
        clipSliceBound(end, shape[axis]) != shape[axis])
      return false;
  return true;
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

bool TileTransform::isValidStaticMapping() const {
  auto input = getInShape();
  auto output = getOutShape();
  if (input.size() != output.size() || multiples.size() != input.size())
    return false;
  for (auto [size, multiple, result] :
      llvm::zip_equal(input, multiples, output))
    if (multiple < 0 ||
        (multiple && size > std::numeric_limits<int64_t>::max() / multiple) ||
        size * multiple != result)
      return false;
  return true;
}

bool TileTransform::isIdentity() const {
  return getInShape() == getOutShape() &&
         llvm::all_of(multiples, [](int64_t n) { return n == 1; });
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

using Kind = Transform::Kind;

bool isIntegerArray(Attribute attr) {
  auto array = dyn_cast<ArrayAttr>(attr);
  return array && llvm::all_of(array, [](Attribute element) {
    auto integer = dyn_cast<IntegerAttr>(element);
    return integer && integer.getValue().isSignedIntN(64);
  });
}

bool hasIntegerFields(ArrayAttr record, unsigned count,
    std::optional<unsigned> excludedField = {}) {
  if (record.size() != count)
    return false;
  for (unsigned index = 1; index < count; ++index)
    if (index != excludedField && !isIntegerArray(record[index]))
      return false;
  return true;
}

bool isIntegerCastRecord(ArrayAttr record) {
  if (record.size() != 4 || !isIntegerArray(record[1]))
    return false;
  auto from = dyn_cast<TypeAttr>(record[2]);
  auto to = dyn_cast<TypeAttr>(record[3]);
  return from && to && isExactIntegerCast(from.getValue(), from.getValue()) &&
         isExactIntegerCast(to.getValue(), to.getValue());
}

bool isQDQRecord(ArrayAttr record) {
  return (record.size() == 4 || record.size() == 5) &&
         isIntegerArray(record[1]) && isa<FloatAttr>(record[2]) &&
         isa<IntegerAttr>(record[3]) &&
         cast<IntegerAttr>(record[3]).getValue().isSignedIntN(64) &&
         (record.size() == 4 ||
             (isa<TypeAttr>(record[4]) &&
                 isa<FloatType>(cast<TypeAttr>(record[4]).getValue())));
}

// Resolve and check the serialized transform once, before constructors index
// its fields. Inspecting an entry does not construct a Transform.
std::optional<Kind> decodeTransformKind(ArrayAttr record) {
  if (!record || record.empty())
    return std::nullopt;
  auto name = dyn_cast<StringAttr>(record[0]);
  if (!name)
    return std::nullopt;
  auto kind = llvm::StringSwitch<std::optional<Kind>>(name.getValue())
                  .Case("Reshape", Kind::Reshape)
                  .Case("Transpose", Kind::Transpose)
                  .Case("Pad", Kind::Pad)
                  .Case("Slice", Kind::Slice)
                  .Case("Tile", Kind::Tile)
                  .Case("Quantize", Kind::Quantize)
                  .Case("Dequantize", Kind::Dequantize)
                  .Case("Cast", Kind::Cast)
                  .Case("IntegerCast", Kind::IntegerCast)
                  .Case("MultiUseConflict", Kind::MultiUseConflict)
                  .Default(std::nullopt);
  if (!kind)
    return std::nullopt;
  switch (*kind) {
  case Kind::Reshape:
    return hasIntegerFields(record, 3) ? kind : std::nullopt;
  case Kind::Transpose:
  case Kind::Tile:
    return hasIntegerFields(record, 4) ? kind : std::nullopt;
  case Kind::Slice:
    return hasIntegerFields(record, 6) ? kind : std::nullopt;
  case Kind::Pad:
    return hasIntegerFields(record, 7, 5) ? kind : std::nullopt;
  case Kind::Quantize:
  case Kind::Dequantize:
    return isQDQRecord(record) ? kind : std::nullopt;
  case Kind::Cast:
    return CastTransform::isValidRecord(record) ? kind : std::nullopt;
  case Kind::IntegerCast:
    return isIntegerCastRecord(record) ? kind : std::nullopt;
  case Kind::MultiUseConflict:
    return record.size() == 1 ? kind : std::nullopt;
  case Kind::List:
    return std::nullopt;
  }
  llvm_unreachable("unknown tensor-name transform kind");
}

} // namespace

bool tensor_name::isTransformRecord(Attribute attr) {
  return decodeTransformKind(dyn_cast<ArrayAttr>(attr)).has_value();
}

std::unique_ptr<Transform> fromAttr(ArrayAttr record) {
  auto kind = decodeTransformKind(record);
  if (!kind)
    return nullptr;
  switch (*kind) {
  case Kind::Reshape:
    return std::make_unique<ReshapeTransform>(record);
  case Kind::Transpose:
    return std::make_unique<TransposeTransform>(record);
  case Kind::Pad:
    return std::make_unique<PadTransform>(record);
  case Kind::Slice:
    return std::make_unique<SliceTransform>(record);
  case Kind::Tile:
    return std::make_unique<TileTransform>(record);
  case Kind::Quantize:
    return std::make_unique<QuantizeTransform>(record);
  case Kind::Dequantize:
    return std::make_unique<DequantizeTransform>(record);
  case Kind::Cast:
    return CastTransform::fromRecord(record);
  case Kind::IntegerCast:
    return std::make_unique<IntegerCastTransform>(record);
  case Kind::MultiUseConflict:
    return std::make_unique<MultiUseConflict>();
  case Kind::List:
    return nullptr;
  }
  llvm_unreachable("unknown tensor-name transform kind");
}

} // namespace onnx_mlir
