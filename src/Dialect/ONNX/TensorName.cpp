// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <algorithm>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>

#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <llvm/Support/ErrorHandling.h>
#include <llvm/Support/raw_ostream.h>
#include <mlir/Dialect/Utils/ReshapeOpsUtils.h>
#include <mlir/IR/AsmState.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/TypeUtilities.h>
#include <mlir/Interfaces/SideEffectInterfaces.h>

#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/TensorNameCast.hpp"
#include "src/Interface/TensorNameInference.hpp"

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

std::unique_ptr<Transform> fromOp(Operation *op) {
  if (op && isa<ONNXCastOp, XFECastOp>(op))
    return CastTransform::fromActualOp(op);
  if (auto nameInf = dyn_cast_if_present<mlir::TensorNameInference>(op))
    return nameInf.inferTensorNameTransform();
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

// == TensorName == //

TensorName::TensorName(std::string name) : name(std::move(name)) {}

namespace {

struct TensorNameAttribute {
  Attribute value;
  bool invalid = false;
};

TensorNameAttribute getTensorNameAttribute(Value value) {
  if (auto result = dyn_cast<OpResult>(value)) {
    Attribute attr = result.getOwner()->getAttr("ResultNames");
    if (!attr)
      return {};
    auto names = dyn_cast<ArrayAttr>(attr);
    if (!names)
      return {attr, true};
    if (result.getResultNumber() < names.size()) {
      Attribute entry = names[result.getResultNumber()];
      // Unit is not a result-name record.
      return {entry, isa<UnitAttr>(entry)};
    }
  } else if (auto argument = dyn_cast<BlockArgument>(value)) {
    auto function =
        dyn_cast_or_null<func::FuncOp>(argument.getOwner()->getParentOp());
    if (function && argument.getOwner() == &function.front()) {
      Attribute attr =
          function.getArgAttr(argument.getArgNumber(), "onnx.name");
      return {attr, attr && !isa<StringAttr>(attr)};
    }
  }
  return {};
}

} // namespace

TensorName::TensorName(Value value) {
  *this = getTensorNames(value).getUniqueName();
}

TensorName::TensorName(Attribute attr) {
  *this = TensorNameEntry::parse(attr).getUniqueName();
}

namespace {

bool isIntegerArray(Attribute attr) {
  auto array = dyn_cast<ArrayAttr>(attr);
  return array && llvm::all_of(array, [](Attribute element) {
    auto integer = dyn_cast<IntegerAttr>(element);
    return integer && integer.getValue().isSignedIntN(64);
  });
}

// Check before invoking the legacy transform constructors, which use casts and
// positional indexing. Full coordinate/source validation belongs to the user.
bool isTransformRecord(Attribute attr) {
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

// A typed Cast may know only one side's rank. Do not let the unknown side
// hide a definite contradiction at the other side or at an adjacent frame.
bool hasRecordedInputRank(const Transform &transform) {
  if (auto cast = dyn_cast<CastTransform>(&transform))
    return isa<RankedTensorType>(cast->getInputType());
  return transform.hasRankedShape();
}

bool hasRecordedOutputRank(const Transform &transform) {
  if (auto cast = dyn_cast<CastTransform>(&transform))
    return isa<RankedTensorType>(cast->getOutputType());
  return transform.hasRankedShape();
}

bool contradictsRecordedShape(
    ArrayRef<int64_t> first, ArrayRef<int64_t> second) {
  if (first.size() != second.size())
    return true;
  return llvm::any_of(llvm::zip_equal(first, second), [](auto dimensions) {
    auto [a, b] = dimensions;
    return a >= 0 && b >= 0 && a != b;
  });
}

bool hasStaticRecordedShape(ArrayRef<int64_t> shape) {
  // Recorded histories also use -1 for unresolved extents.
  return llvm::all_of(shape, [](int64_t dimension) { return dimension >= 0; });
}

bool hasValidRecordedTransform(const Transform &transform);

void appendNormalizedViewHistory(SmallVectorImpl<Attribute> &normalized,
    ArrayAttr attribute, MLIRContext *context);

void canonicalizeAlternatives(SmallVectorImpl<ArrayAttr> &alternatives) {
  if (alternatives.size() < 2)
    return;
  AsmState printerState(alternatives.front().getContext());
  SmallVector<std::pair<std::string, ArrayAttr>> ordered;
  for (ArrayAttr record : alternatives) {
    std::string key;
    llvm::raw_string_ostream stream(key);
    record.print(stream, printerState);
    stream.flush();
    ordered.emplace_back(std::move(key), record);
  }
  llvm::sort(ordered, [](const auto &left, const auto &right) {
    return left.first < right.first;
  });
  alternatives.clear();
  for (const auto &[key, record] : ordered)
    if (alternatives.empty() || alternatives.back() != record)
      alternatives.push_back(record);
}

} // namespace

TensorNameEntry TensorNameEntry::invalid() {
  TensorNameEntry entry;
  entry.state = State::Invalid;
  return entry;
}

TensorNameEntry TensorNameEntry::explicitUnknown() {
  TensorNameEntry entry;
  entry.state = State::Unknown;
  entry.unknown = true;
  return entry;
}

TensorNameEntry TensorNameEntry::parse(Attribute attr) {
  return parseImpl(attr, /*canonicalize=*/true);
}

TensorNameEntry TensorNameEntry::parseForInspection(Attribute attr) {
  return parseImpl(attr, /*canonicalize=*/false);
}

TensorNameEntry TensorNameEntry::parseImpl(Attribute attr, bool canonicalize) {
  TensorNameEntry entry;
  if (!attr)
    return entry;
  if (isa<UnitAttr>(attr)) {
    entry.state = State::NoOverride;
    return entry;
  }
  if (auto name = dyn_cast<StringAttr>(attr)) {
    entry.unknown = name.getValue().empty();
    entry.legacyEmptyResult = entry.unknown;
    entry.state = entry.unknown ? State::Unknown : State::Known;
    if (!entry.unknown)
      entry.alternatives.push_back(ArrayAttr::get(attr.getContext(), {attr}));
    return entry;
  }
  SmallVector<Attribute> worklist{attr};
  while (!worklist.empty()) {
    auto record = dyn_cast<ArrayAttr>(worklist.pop_back_val());
    if (!record || record.empty()) {
      entry.state = State::Invalid;
      entry.alternatives.clear();
      return entry;
    }
    if (auto name = dyn_cast<StringAttr>(record[0])) {
      if ((name.getValue().empty() && record.size() != 1) ||
          !llvm::all_of(record.getValue().drop_front(), isTransformRecord)) {
        entry.state = State::Invalid;
        entry.alternatives.clear();
        return entry;
      }
      if (name.getValue().empty())
        entry.unknown = true;
      else
        entry.alternatives.push_back(record);
    } else {
      for (Attribute child : llvm::reverse(record))
        worklist.push_back(child);
    }
  }
  if (canonicalize)
    canonicalizeAlternatives(entry.alternatives);
  entry.state = entry.unknown ? State::Unknown : State::Known;
  return entry;
}

bool TensorNameEntry::blocksSingleNameFallback(
    bool /*allowEmptyResultName*/) const {
  return state == State::Invalid || alternatives.size() > 1;
}

TensorName TensorNameEntry::getUniqueName() const {
  if (state == State::Invalid || alternatives.size() != 1)
    return TensorName("");
  // Records were validated on entry. Construct the scalar projection without
  // decoding/normalizing the same entry again.
  auto record = alternatives.front();
  TensorName result("");
  result.name = cast<StringAttr>(record[0]).getValue().str();
  for (Attribute transform : record.getValue().drop_front())
    result.transforms.push_back(fromAttr(cast<ArrayAttr>(transform)));
  return result;
}

Attribute TensorNameEntry::toAttr(MLIRContext *context) const {
  if (state == State::Absent)
    return {};
  if (state == State::NoOverride)
    return UnitAttr::get(context);
  if (state == State::Invalid)
    return StringAttr::get(context, "");
  if (alternatives.empty()) {
    auto empty = StringAttr::get(context, "");
    return unknown && !legacyEmptyResult
               ? Attribute(ArrayAttr::get(context, {empty}))
               : Attribute(empty);
  }
  if (!unknown && alternatives.size() == 1) {
    auto record = alternatives.front();
    return record.size() == 1 ? record[0] : record;
  }
  SmallVector<Attribute> records;
  if (unknown)
    records.push_back(ArrayAttr::get(context, {StringAttr::get(context, "")}));
  llvm::append_range(records, alternatives);
  return ArrayAttr::get(context, records);
}

TensorNameEntry TensorNameEntry::withPlainNameSuffix(
    StringRef suffix, MLIRContext *context) const {
  TensorNameEntry result = *this;
  result.alternatives.clear();
  for (ArrayAttr record : alternatives) {
    SmallVector<Attribute> updated(record.getValue());
    if (record.size() == 1)
      updated[0] = StringAttr::get(
          context, cast<StringAttr>(record[0]).getValue().str() + suffix.str());
    result.alternatives.push_back(ArrayAttr::get(context, updated));
  }
  canonicalizeAlternatives(result.alternatives);
  return result;
}

TensorNameEntry TensorNameEntry::appendTransform(
    const Transform &transform, MLIRContext *context) const {
  if (alternatives.empty())
    return *this;
  if (auto *list = dyn_cast<ListTransform>(&transform)) {
    TensorNameEntry result = *this;
    for (const auto &suffix : list->transforms) {
      if (!suffix)
        return TensorNameEntry::invalid();
      result = result.appendTransform(*suffix, context);
      if (result.getState() == State::Invalid)
        return result;
    }
    return result;
  }
  auto suffix = transform.toAttr(context);
  if (!isTransformRecord(suffix)) {
    TensorNameEntry invalid;
    invalid.state = State::Invalid;
    return invalid;
  }
  TensorNameEntry result = *this;
  result.alternatives.clear();
  for (ArrayAttr record : alternatives) {
    TensorName name(record);
    auto transforms = name.getTransforms();
    const Transform *last = nullptr;
    for (auto *previous : transforms)
      if (!isa<MultiUseConflict>(previous))
        last = previous;
    // An unresolved frame is not a contradiction; retain it for validation.
    if (last && hasRecordedOutputRank(*last) &&
        hasRecordedInputRank(transform) && !isa<MultiUseConflict>(&transform) &&
        contradictsRecordedShape(last->getOutShape(), transform.getInShape())) {
      result.state = State::Invalid;
      result.alternatives.clear();
      return result;
    }
    SmallVector<Attribute> updated(record.getValue());
    // Rewriting a view and then its inverse must restore the same history.
    appendNormalizedViewHistory(updated, cast<ArrayAttr>(suffix), context);
    result.alternatives.push_back(ArrayAttr::get(context, updated));
  }
  canonicalizeAlternatives(result.alternatives);
  return result;
}

namespace {

std::optional<int64_t> checkedShapeProduct(ArrayRef<int64_t> shape) {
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

std::optional<int64_t> checkedShapeSum(int64_t left, int64_t right) {
  if ((right > 0 && left > std::numeric_limits<int64_t>::max() - right) ||
      (right < 0 && left < std::numeric_limits<int64_t>::min() - right))
    return std::nullopt;
  return left + right;
}

bool hasValidRecordedTransform(const Transform &transform) {
  if (isa<MultiUseConflict>(&transform) || !transform.hasRankedShape())
    return false;
  auto input = transform.getInShape();
  auto output = transform.getOutShape();
  if (llvm::any_of(input, [](int64_t size) { return size < 0; }) ||
      llvm::any_of(output, [](int64_t size) { return size < 0; }))
    return false;
  if (isa<ReshapeTransform>(&transform)) {
    auto inputCount = checkedShapeProduct(input);
    auto outputCount = checkedShapeProduct(output);
    return inputCount && outputCount && inputCount == outputCount;
  }
  if (input.size() != output.size())
    return false;
  if (auto transpose = dyn_cast<TransposeTransform>(&transform)) {
    auto permutation = transpose->getPerm();
    if (permutation.size() != input.size())
      return false;
    SmallVector<bool> seen(input.size(), false);
    for (auto [axis, source] : llvm::enumerate(permutation)) {
      if (source < 0 || static_cast<size_t>(source) >= input.size() ||
          seen[source] || output[axis] != input[source])
        return false;
      seen[source] = true;
    }
    return true;
  }
  if (auto tile = dyn_cast<TileTransform>(&transform)) {
    auto multiples = tile->getMultiples();
    if (multiples.size() != input.size())
      return false;
    for (auto [size, multiple, result] :
        llvm::zip_equal(input, multiples, output))
      if (multiple < 0 ||
          (multiple && size > std::numeric_limits<int64_t>::max() / multiple) ||
          size * multiple != result)
        return false;
    return true;
  }
  auto slice = dyn_cast<SliceTransform>(&transform);
  auto pad = dyn_cast<PadTransform>(&transform);
  if (!slice && !pad)
    return isa<QuantizeTransform, DequantizeTransform, IntegerCastTransform,
               CastTransform>(&transform) &&
           input == output;

  auto axes = slice ? slice->getAxes() : pad->getAxes();
  auto starts = slice ? slice->getStarts() : pad->getStarts();
  auto ends = slice ? slice->getEnds() : pad->getEnds();
  if (axes.size() != starts.size() || axes.size() != ends.size())
    return false;
  SmallVector<int64_t> expected(input);
  SmallVector<bool> seen(input.size(), false);
  for (auto [axis, start, end] : llvm::zip_equal(axes, starts, ends)) {
    if (axis < 0 || static_cast<size_t>(axis) >= input.size() || seen[axis])
      return false;
    seen[axis] = true;
    if (slice) {
      // Recorded Slice uses unit steps. Match ONNX clipping of signed bounds.
      const auto clip = [&](int64_t bound) {
        return std::clamp(
            bound < 0 ? bound + input[axis] : bound, int64_t{0}, input[axis]);
      };
      expected[axis] = std::max(clip(end) - clip(start), int64_t{0});
    } else {
      auto size = checkedShapeSum(input[axis], start);
      if (!size)
        return false;
      size = checkedShapeSum(*size, end);
      if (!size || *size < 0)
        return false;
      expected[axis] = *size;
    }
  }
  return ArrayRef<int64_t>(expected) == output;
}

bool hasValidRecordedEndpoint(const TensorNameEntry &entry, Type endpointType) {
  // Unknown records retain uncertainty without invalidating independently
  // recorded alternatives. Validate each actual named history below.
  if (entry.getState() != TensorNameEntry::State::Known &&
      entry.getState() != TensorNameEntry::State::Unknown)
    return false;
  for (ArrayAttr record : entry.getAlternatives()) {
    TensorName name(record);
    const Transform *previous = nullptr;
    Type recordedElementType;
    for (Transform *transform : name.getTransforms()) {
      if ((previous &&
              (!previous->hasRankedShape() || !transform->hasRankedShape() ||
                  previous->getOutShape() != transform->getInShape())) ||
          !hasValidRecordedTransform(*transform))
        return false;
      Type fromType, toType;
      if (auto quantize = dyn_cast<QuantizeTransform>(transform)) {
        fromType = quantize->getFromDType();
        toType = quantize->getToDType();
      } else if (auto dequantize = dyn_cast<DequantizeTransform>(transform)) {
        fromType = dequantize->getFromDType();
        toType = dequantize->getToDType();
      } else if (auto cast = dyn_cast<IntegerCastTransform>(transform)) {
        fromType = cast->getFromDType();
        toType = cast->getToDType();
      } else if (auto cast = dyn_cast<CastTransform>(transform)) {
        fromType = cast->getFromDType();
        toType = cast->getToDType();
      }
      if (fromType) {
        if (recordedElementType && recordedElementType != fromType)
          return false;
        recordedElementType = toType;
      }
      previous = transform;
    }
    // Shape-only views preserve the last encoded dtype. No base/source dtype
    // is inferred before the first typed record supplies one.
    if (recordedElementType) {
      auto shaped = dyn_cast<ShapedType>(endpointType);
      if (!shaped || shaped.getElementType() != recordedElementType)
        return false;
    }
    if (previous) {
      auto ranked = dyn_cast<RankedTensorType>(endpointType);
      if (!ranked || !previous->hasRankedShape() ||
          previous->getOutShape() != ranked.getShape())
        return false;
    }
  }
  return true;
}

} // namespace

namespace {

// Moving unit axes does not change the flat element order.
bool isReshapeEquivalentView(const Transform &transform) {
  if (isa<ReshapeTransform>(&transform))
    return true;
  auto transpose = dyn_cast<TransposeTransform>(&transform);
  if (!transpose)
    return false;
  int64_t previousAxis = -1;
  for (int64_t axis : transpose->getPerm()) {
    if (transpose->getInShape()[axis] == 1)
      continue;
    if (axis < previousAxis)
      return false;
    previousAxis = axis;
  }
  return true;
}

bool isIdentityView(const Transform &transform) {
  auto input = transform.getInShape();
  if (input != transform.getOutShape())
    return false;
  if (isReshapeEquivalentView(transform))
    return true;
  if (auto tile = dyn_cast<TileTransform>(&transform))
    return llvm::all_of(tile->getMultiples(), [](int64_t n) { return n == 1; });
  if (auto pad = dyn_cast<PadTransform>(&transform))
    return llvm::all_of(pad->getStarts(), [](int64_t n) { return n == 0; }) &&
           llvm::all_of(pad->getEnds(), [](int64_t n) { return n == 0; });
  if (auto slice = dyn_cast<SliceTransform>(&transform)) {
    for (auto [axis, start, end] : llvm::zip_equal(
             slice->getAxes(), slice->getStarts(), slice->getEnds())) {
      const auto clip = [&](int64_t bound) {
        return std::clamp(
            bound < 0 ? bound + input[axis] : bound, int64_t{0}, input[axis]);
      };
      if (clip(start) != 0 || clip(end) != input[axis])
        return false;
    }
    return true;
  }
  return false;
}

std::unique_ptr<Transform> composeAdjacentViews(
    ArrayAttr previous, const Transform &next) {
  auto first = fromAttr(previous);
  if (!first || !hasValidRecordedTransform(*first) ||
      !hasValidRecordedTransform(next) ||
      first->getOutShape() != next.getInShape())
    return {};
  if (isReshapeEquivalentView(*first) && isReshapeEquivalentView(next))
    return std::make_unique<ReshapeTransform>(
        first->getInShape(), next.getOutShape());
  auto firstTranspose = dyn_cast<TransposeTransform>(first.get());
  auto nextTranspose = dyn_cast<TransposeTransform>(&next);
  if (!firstTranspose || !nextTranspose)
    return {};
  SmallVector<int64_t> permutation;
  for (int64_t axis : nextTranspose->getPerm())
    permutation.push_back(firstTranspose->getPerm()[axis]);
  return std::make_unique<TransposeTransform>(
      first->getInShape(), permutation, next.getOutShape());
}

// A unit-step slice can select one complete copy of a tiled tensor. Allow
// inserted/removed unit axes between them, but no regrouping of active axes.
std::unique_ptr<Transform> composeTileCopySlice(const TileTransform &tile,
    const ReshapeTransform *reshape, const SliceTransform &slice) {
  if (!hasValidRecordedTransform(tile) ||
      (reshape && !hasValidRecordedTransform(*reshape)) ||
      !hasValidRecordedTransform(slice) ||
      tile.getOutShape() !=
          (reshape ? reshape->getInShape() : slice.getInShape()) ||
      (reshape && reshape->getOutShape() != slice.getInShape()))
    return {};

  if (llvm::any_of(slice.getOutShape(), [](int64_t size) { return size <= 0; }))
    return {};
  auto tiledShape = tile.getOutShape();
  auto slicedShape = slice.getInShape();
  SmallVector<int64_t> starts(slicedShape.size(), 0);
  for (auto [axis, start] : llvm::zip_equal(slice.getAxes(), slice.getStarts()))
    starts[axis] = std::clamp(start < 0 ? start + slicedShape[axis] : start,
        int64_t{0}, slicedShape[axis]);

  size_t slicedAxis = 0;
  for (auto [axis, size] : llvm::enumerate(tiledShape)) {
    const int64_t original = tile.getInShape()[axis];
    if (original <= 0 || size <= 0)
      return {};
    if (size == 1)
      continue;
    while (slicedAxis < slicedShape.size() && slicedShape[slicedAxis] == 1)
      ++slicedAxis;
    if (slicedAxis == slicedShape.size() || slicedShape[slicedAxis] != size ||
        slice.getOutShape()[slicedAxis] != original ||
        starts[slicedAxis] % original != 0)
      return {};
    ++slicedAxis;
  }
  while (slicedAxis < slicedShape.size() && slicedShape[slicedAxis] == 1)
    ++slicedAxis;
  if (slicedAxis != slicedShape.size())
    return {};
  auto view = std::make_unique<ReshapeTransform>(
      tile.getInShape(), slice.getOutShape());
  return hasValidRecordedTransform(*view) ? std::move(view) : nullptr;
}

// Cropping exactly the original region removes padding without changing any
// source element. Cropping away source elements cannot be inverted this way.
bool sliceRestoresPaddedInput(
    const PadTransform &pad, const SliceTransform &slice) {
  if (!hasValidRecordedTransform(pad) || !hasValidRecordedTransform(slice) ||
      pad.getOutShape() != slice.getInShape() ||
      pad.getInShape() != slice.getOutShape() ||
      llvm::any_of(pad.getStarts(), [](int64_t x) { return x < 0; }) ||
      llvm::any_of(pad.getEnds(), [](int64_t x) { return x < 0; }))
    return false;
  SmallVector<int64_t> sourceStarts(pad.getInShape().size(), 0);
  for (auto [axis, start] : llvm::zip_equal(pad.getAxes(), pad.getStarts()))
    sourceStarts[axis] = start;
  SmallVector<int64_t> selectedStarts(pad.getInShape().size(), 0);
  for (auto [axis, start] :
      llvm::zip_equal(slice.getAxes(), slice.getStarts())) {
    int64_t size = slice.getInShape()[axis];
    selectedStarts[axis] =
        std::clamp(start < 0 ? start + size : start, int64_t{0}, size);
  }
  return sourceStarts == selectedStarts;
}

// Pull a rectangular selection through a unit-axis view or a contiguous
// collapse. A collapsed interval must describe exactly one source rectangle.
bool liftReshapedCrop(const ReshapeTransform &reshape,
    SmallVector<int64_t> &starts, SmallVector<int64_t> &ends) {
  auto input = reshape.getInShape();
  auto output = reshape.getOutShape();
  SmallVector<int64_t> liftedStarts(input.size(), 0), liftedEnds(input);
  size_t nextAxis = 0;
  bool unitOnly = true;
  for (auto [axis, size] : llvm::enumerate(input)) {
    if (size == 1)
      continue;
    while (nextAxis < output.size() && output[nextAxis] == 1)
      ++nextAxis;
    if (nextAxis == output.size() || output[nextAxis] != size) {
      unitOnly = false;
      break;
    }
    liftedStarts[axis] = starts[nextAxis];
    liftedEnds[axis] = ends[nextAxis++];
  }
  while (nextAxis < output.size() && output[nextAxis] == 1)
    ++nextAxis;
  if (unitOnly && nextAxis == output.size()) {
    starts = std::move(liftedStarts);
    ends = std::move(liftedEnds);
    return true;
  }
  if (input.size() <= output.size())
    return false;
  auto groups = getReassociationIndicesForCollapse(input, output);
  if (!groups)
    return false;
  for (auto [axis, group] : llvm::enumerate(*groups)) {
    int64_t first = starts[axis], last = ends[axis] - 1;
    for (int64_t sourceAxis : llvm::reverse(group)) {
      liftedStarts[sourceAxis] = first % input[sourceAxis];
      liftedEnds[sourceAxis] = last % input[sourceAxis] + 1;
      first /= input[sourceAxis];
      last /= input[sourceAxis];
    }
    if (first || last)
      return false;
    bool differs = false;
    SmallVector<int64_t> extents;
    for (int64_t sourceAxis : group) {
      const int64_t begin = liftedStarts[sourceAxis];
      const int64_t end = liftedEnds[sourceAxis];
      if (end <= begin || (differs && (begin != 0 || end != input[sourceAxis])))
        return false;
      differs |= end - begin > 1;
      extents.push_back(end - begin);
    }
    auto volume = checkedShapeProduct(extents);
    if (!volume || *volume != ends[axis] - starts[axis])
      return false;
  }
  starts = std::move(liftedStarts);
  ends = std::move(liftedEnds);
  return true;
}

// Only an exact pullback to Pad's original region can remove the padding.
// Keep the restricted view sequence, including every real permutation.
std::optional<SmallVector<Attribute>> composePaddedViewSlice(
    const PadTransform &pad, ArrayRef<ArrayAttr> views,
    const SliceTransform &slice, MLIRContext *context) {
  if (!hasValidRecordedTransform(pad) || !hasValidRecordedTransform(slice))
    return std::nullopt;
  SmallVector<int64_t> shape(slice.getInShape());
  SmallVector<int64_t> starts(shape.size(), 0), ends(shape);
  for (auto [axis, start, end] :
      llvm::zip_equal(slice.getAxes(), slice.getStarts(), slice.getEnds())) {
    starts[axis] = std::clamp(
        start < 0 ? start + shape[axis] : start, int64_t{0}, shape[axis]);
    ends[axis] =
        std::clamp(end < 0 ? end + shape[axis] : end, int64_t{0}, shape[axis]);
  }
  SmallVector<Attribute> restricted;
  for (ArrayAttr attribute : llvm::reverse(views)) {
    auto view = fromAttr(attribute);
    if (!view || !hasValidRecordedTransform(*view) ||
        !llvm::equal(view->getOutShape(), shape) ||
        llvm::any_of(view->getInShape(), [](int64_t x) { return x <= 0; }) ||
        llvm::any_of(shape, [](int64_t x) { return x <= 0; }) ||
        !checkedShapeProduct(view->getInShape()) || !checkedShapeProduct(shape))
      return std::nullopt;
    SmallVector<int64_t> selectedOutput;
    for (auto [begin, end] : llvm::zip_equal(starts, ends)) {
      if (begin < 0 || end <= begin)
        return std::nullopt;
      selectedOutput.push_back(end - begin);
    }
    auto transpose = dyn_cast<TransposeTransform>(view.get());
    if (transpose) {
      SmallVector<int64_t> inputStarts(shape.size()), inputEnds(shape.size());
      for (auto [axis, sourceAxis] : llvm::enumerate(transpose->getPerm())) {
        inputStarts[sourceAxis] = starts[axis];
        inputEnds[sourceAxis] = ends[axis];
      }
      starts = std::move(inputStarts);
      ends = std::move(inputEnds);
    } else if (auto reshape = dyn_cast<ReshapeTransform>(view.get())) {
      if (!liftReshapedCrop(*reshape, starts, ends))
        return std::nullopt;
    } else {
      return std::nullopt;
    }
    SmallVector<int64_t> selectedInput;
    for (auto [begin, end] : llvm::zip_equal(starts, ends))
      selectedInput.push_back(end - begin);
    std::unique_ptr<Transform> cropped;
    if (transpose)
      cropped = std::make_unique<TransposeTransform>(
          selectedInput, transpose->getPerm(), selectedOutput);
    else
      cropped =
          std::make_unique<ReshapeTransform>(selectedInput, selectedOutput);
    if (!hasValidRecordedTransform(*cropped))
      return std::nullopt;
    restricted.push_back(cropped->toAttr(context));
    shape.assign(view->getInShape().begin(), view->getInShape().end());
  }
  SmallVector<int64_t> output, axes(starts.size());
  for (auto [begin, end] : llvm::zip_equal(starts, ends))
    output.push_back(end - begin);
  std::iota(axes.begin(), axes.end(), 0);
  SliceTransform lifted(shape, starts, ends, axes, output);
  if (!sliceRestoresPaddedInput(pad, lifted))
    return std::nullopt;
  std::reverse(restricted.begin(), restricted.end());
  return restricted;
}

void appendNormalizedViewHistory(SmallVectorImpl<Attribute> &normalized,
    ArrayAttr attribute, MLIRContext *context) {
  auto transform = fromAttr(attribute);
  // Preserve malformed controls for validation; simplifying must not hide them.
  if (!transform || !hasValidRecordedTransform(*transform)) {
    normalized.push_back(attribute);
    return;
  }
  if (isIdentityView(*transform))
    return;
  if (auto slice = dyn_cast<SliceTransform>(transform.get());
      slice && normalized.size() > 1) {
    auto previous = fromAttr(cast<ArrayAttr>(normalized.back()));
    if (auto pad = dyn_cast_or_null<PadTransform>(previous.get());
        pad && sliceRestoresPaddedInput(*pad, *slice)) {
      normalized.pop_back();
      return;
    }
    size_t runStart = normalized.size();
    SmallVector<ArrayAttr> views;
    while (runStart > 1) {
      auto viewAttr = cast<ArrayAttr>(normalized[runStart - 1]);
      auto view = fromAttr(viewAttr);
      if (!isa_and_nonnull<ReshapeTransform, TransposeTransform>(view.get()))
        break;
      --runStart;
    }
    if (runStart > 1 && runStart < normalized.size()) {
      auto first = fromAttr(cast<ArrayAttr>(normalized[runStart - 1]));
      if (auto pad = dyn_cast_or_null<PadTransform>(first.get())) {
        for (size_t index = runStart; index < normalized.size(); ++index)
          views.push_back(cast<ArrayAttr>(normalized[index]));
        if (auto restricted =
                composePaddedViewSlice(*pad, views, *slice, context)) {
          normalized.resize(runStart - 1);
          for (Attribute view : *restricted)
            appendNormalizedViewHistory(
                normalized, cast<ArrayAttr>(view), context);
          return;
        }
      }
    }
    auto reshape = dyn_cast_or_null<ReshapeTransform>(previous.get());
    const size_t consumed = reshape ? 2 : 1;
    if (normalized.size() > consumed) {
      auto first =
          fromAttr(cast<ArrayAttr>(normalized[normalized.size() - consumed]));
      if (auto tile = dyn_cast_or_null<TileTransform>(first.get())) {
        if (auto view = composeTileCopySlice(*tile, reshape, *slice)) {
          normalized.resize(normalized.size() - consumed);
          appendNormalizedViewHistory(
              normalized, cast<ArrayAttr>(view->toAttr(context)), context);
          return;
        }
      }
    }
  }
  if (normalized.size() > 1) {
    auto previous = cast<ArrayAttr>(normalized.back());
    if (auto composed = composeAdjacentViews(previous, *transform)) {
      normalized.pop_back();
      if (!isIdentityView(*composed))
        normalized.push_back(composed->toAttr(context));
      return;
    }
  }
  normalized.push_back(attribute);
}

// A digit contributes coordinate * stride within one original source axis.
// Axis identity and stride distinguish equally sized axes and digit
// permutations.
struct AxisSegment {
  int64_t axis;
  int64_t stride;
  int64_t extent;

  bool operator==(const AxisSegment &other) const {
    return axis == other.axis && stride == other.stride &&
           extent == other.extent;
  }
};

struct AxisSegmentViewRun {
  SmallVector<int64_t> sourceShape;
  SmallVector<SmallVector<AxisSegment>> words;
};

AxisSegmentViewRun startAxisSegmentViewRun(ArrayRef<int64_t> shape) {
  AxisSegmentViewRun run;
  llvm::append_range(run.sourceShape, shape);
  for (auto [axis, size] : llvm::enumerate(shape)) {
    run.words.emplace_back();
    if (size != 1)
      run.words.back().push_back({static_cast<int64_t>(axis), 1, size});
  }
  return run;
}

// Consume whole digits or split one exactly into high and low digits.
// Non-divisible crossings end the run. Failure never changes the previous run.
bool regroupAxisSegments(AxisSegmentViewRun &run, ArrayRef<int64_t> shape) {
  SmallVector<AxisSegment> segments;
  for (const auto &word : run.words)
    llvm::append_range(segments, word);
  SmallVector<SmallVector<AxisSegment>> words;
  size_t next = 0;
  for (int64_t size : shape) {
    int64_t remaining = size;
    words.emplace_back();
    while (remaining > 1) {
      if (next == segments.size())
        return false;
      auto segment = segments[next];
      if (remaining % segment.extent == 0) {
        words.back().push_back(segment);
        remaining /= segment.extent;
        ++next;
      } else if (segment.extent % remaining == 0) {
        const int64_t lowExtent = segment.extent / remaining;
        auto highStride = checkedShapeProduct({segment.stride, lowExtent});
        if (!highStride)
          return false;
        words.back().push_back({segment.axis, *highStride, remaining});
        segments[next] = {segment.axis, segment.stride, lowExtent};
        remaining = 1;
      } else {
        return false;
      }
    }
  }
  if (next != segments.size())
    return false;
  run.words = std::move(words);
  return true;
}

void appendCanonicalAxisSegmentRun(SmallVectorImpl<Attribute> &output,
    const AxisSegmentViewRun &run, ArrayRef<int64_t> endpoint,
    MLIRContext *context) {
  SmallVector<AxisSegment> segments;
  for (const auto &word : run.words) {
    for (auto segment : word) {
      if (!segments.empty() && segments.back().axis == segment.axis) {
        auto upper = checkedShapeProduct({segment.stride, segment.extent});
        auto extent =
            checkedShapeProduct({segments.back().extent, segment.extent});
        if (upper && extent && segments.back().stride == *upper) {
          segments.back() = {segment.axis, segment.stride, *extent};
          continue;
        }
      }
      segments.push_back(segment);
    }
  }
  auto sourceSegments = segments;
  llvm::sort(sourceSegments, [](const auto &left, const auto &right) {
    return left.axis != right.axis ? left.axis < right.axis
                                   : left.stride > right.stride;
  });
  SmallVector<int64_t> sourceShape, permutation, permutedShape;
  for (const auto &segment : sourceSegments)
    sourceShape.push_back(segment.extent);
  for (const auto &segment : segments) {
    auto found = llvm::find(sourceSegments, segment);
    assert(found != sourceSegments.end());
    permutation.push_back(std::distance(sourceSegments.begin(), found));
    permutedShape.push_back(segment.extent);
  }
  ReshapeTransform refineSource(run.sourceShape, sourceShape);
  appendNormalizedViewHistory(
      output, cast<ArrayAttr>(refineSource.toAttr(context)), context);
  TransposeTransform transpose(sourceShape, permutation, permutedShape);
  appendNormalizedViewHistory(
      output, cast<ArrayAttr>(transpose.toAttr(context)), context);
  ReshapeTransform restoreShape(permutedShape, endpoint);
  appendNormalizedViewHistory(
      output, cast<ArrayAttr>(restoreShape.toAttr(context)), context);
}

// Canonical keys refine source axes into ordered digits, permute them, then
// restore the endpoint. Partial/numeric transforms and non-divisible reshape
// crossings end a run. Only comparison keys reach this function.
SmallVector<Attribute> canonicalizeAxisSegmentViews(
    ArrayRef<Attribute> history, MLIRContext *context) {
  SmallVector<Attribute> result{history.front()};
  std::optional<AxisSegmentViewRun> run;
  SmallVector<int64_t> endpoint;
  auto flush = [&] {
    if (run) {
      appendCanonicalAxisSegmentRun(result, *run, endpoint, context);
      run.reset();
    }
  };
  for (Attribute attribute : history.drop_front()) {
    auto transform = fromAttr(cast<ArrayAttr>(attribute));
    auto reshape = dyn_cast_or_null<ReshapeTransform>(transform.get());
    auto transpose = dyn_cast_or_null<TransposeTransform>(transform.get());
    const bool supported =
        transform && (reshape || transpose) &&
        hasValidRecordedTransform(*transform) &&
        checkedShapeProduct(transform->getInShape()) &&
        checkedShapeProduct(transform->getOutShape()) &&
        llvm::all_of(
            transform->getInShape(), [](int64_t n) { return n > 0; }) &&
        llvm::all_of(transform->getOutShape(), [](int64_t n) { return n > 0; });
    if (!supported) {
      flush();
      result.push_back(attribute);
      continue;
    }
    if (!run) {
      run = startAxisSegmentViewRun(transform->getInShape());
      endpoint.assign(
          transform->getInShape().begin(), transform->getInShape().end());
    }
    if (reshape) {
      if (!regroupAxisSegments(*run, reshape->getOutShape())) {
        flush();
        appendNormalizedViewHistory(
            result, cast<ArrayAttr>(attribute), context);
        continue;
      }
    } else {
      SmallVector<SmallVector<AxisSegment>> words;
      for (int64_t axis : transpose->getPerm())
        words.push_back(run->words[axis]);
      run->words = std::move(words);
    }
    endpoint.assign(
        transform->getOutShape().begin(), transform->getOutShape().end());
  }
  flush();
  return result;
}

} // namespace

TensorNameHistoryValidation validateTensorNameHistory(
    ArrayAttr record, Type endpointType) {
  using Result = TensorNameHistoryValidation;
  auto entry = TensorNameEntry::parseForInspection(record);
  if (entry.getState() == TensorNameEntry::State::Invalid)
    return Result::InvalidEncoding;
  if (entry.hasUnknown())
    return Result::Unknown;
  auto alternatives = entry.getAlternatives();
  if (entry.getState() != TensorNameEntry::State::Known ||
      alternatives.size() != 1 || alternatives.front() != record)
    return Result::InvalidEncoding;

  TensorName name = entry.getUniqueName();
  const Transform *previous = nullptr;
  Type encodedElementType;
  bool unresolved = false;
  for (const Transform *transform : name.getTransforms()) {
    const auto invalidDimension = [](int64_t dimension) {
      return dimension < 0 && dimension != ShapedType::kDynamic &&
             dimension != -1;
    };
    if (llvm::any_of(transform->getInShape(), invalidDimension) ||
        llvm::any_of(transform->getOutShape(), invalidDimension))
      return Result::InvalidTransform;
    if (isa<MultiUseConflict>(transform)) {
      unresolved = true;
      previous = nullptr;
      encodedElementType = {};
      continue;
    }
    bool knownShape = transform->hasRankedShape() &&
                      hasStaticRecordedShape(transform->getInShape()) &&
                      hasStaticRecordedShape(transform->getOutShape());
    // Dynamic dimensions/conflicts do not excuse a later independent static
    // contradiction. Validate each known segment before returning Unsupported.
    unresolved |= !knownShape;
    if (knownShape && !hasValidRecordedTransform(*transform))
      return Result::InvalidTransform;
    if (previous && hasRecordedOutputRank(*previous) &&
        hasRecordedInputRank(*transform) &&
        contradictsRecordedShape(
            previous->getOutShape(), transform->getInShape()))
      return Result::Discontinuous;
    Type fromType, toType;
    if (auto quantize = dyn_cast<QuantizeTransform>(transform)) {
      fromType = quantize->getFromDType();
      toType = quantize->getToDType();
    } else if (auto dequantize = dyn_cast<DequantizeTransform>(transform)) {
      fromType = dequantize->getFromDType();
      toType = dequantize->getToDType();
    } else if (auto cast = dyn_cast<IntegerCastTransform>(transform)) {
      fromType = cast->getFromDType();
      toType = cast->getToDType();
    } else if (auto cast = dyn_cast<CastTransform>(transform)) {
      fromType = cast->getFromDType();
      toType = cast->getToDType();
    }
    if (fromType) {
      if (encodedElementType && encodedElementType != fromType)
        return Result::InvalidTransform;
      encodedElementType = toType;
    }
    previous = transform;
  }
  auto shaped = dyn_cast_or_null<ShapedType>(endpointType);
  if (encodedElementType && shaped &&
      encodedElementType != shaped.getElementType())
    return Result::InvalidTransform;
  auto type = dyn_cast_or_null<RankedTensorType>(endpointType);
  if (type && previous && hasRecordedOutputRank(*previous) &&
      contradictsRecordedShape(previous->getOutShape(), type.getShape()))
    return Result::StaleEndpoint;
  if (!type || !type.hasStaticShape())
    return Result::Unsupported;
  return unresolved ? Result::Unsupported : Result::Valid;
}

static FailureOr<ArrayAttr> normalizeTensorNameViewHistoryOnce(
    ArrayAttr record, Type endpointType) {
  auto entry = TensorNameEntry::parse(record);
  auto alternatives = entry.getAlternatives();
  if (!endpointType || entry.getState() != TensorNameEntry::State::Known ||
      entry.hasUnknown() || alternatives.size() != 1 ||
      alternatives.front() != record ||
      !hasValidRecordedEndpoint(entry, endpointType))
    return failure();

  // A direct identity has no view run to canonicalize.
  if (record.size() == 1)
    return record;

  // Validate before simplifying: an identity-shaped record can still have a
  // stale endpoint, invalid permutation or overflowed shape product.
  SmallVector<Attribute> normalized{record[0]};
  for (Attribute attribute : record.getValue().drop_front()) {
    auto transform = fromAttr(cast<ArrayAttr>(attribute));
    if (auto next = dyn_cast<IntegerCastTransform>(transform.get())) {
      if (next->getFromDType() == next->getToDType())
        continue;
      if (normalized.size() > 1) {
        auto previous = fromAttr(cast<ArrayAttr>(normalized.back()));
        auto first = dyn_cast<IntegerCastTransform>(previous.get());
        // Narrowing is an inverse only on the image of this exact forward cast.
        if (first && first->getInShape() == next->getInShape() &&
            first->getFromDType() == next->getToDType() &&
            first->getToDType() == next->getFromDType() &&
            isExactIntegerCast(first->getFromDType(), first->getToDType())) {
          normalized.pop_back();
          continue;
        }
      }
    }
    appendNormalizedViewHistory(
        normalized, cast<ArrayAttr>(attribute), endpointType.getContext());
  }
  return ArrayAttr::get(endpointType.getContext(),
      canonicalizeAxisSegmentViews(normalized, endpointType.getContext()));
}

// A run emits at most three views. After the first pass, reserve three
// times the input record size to check the resulting key.
// Only a stationary key may be returned. If work runs out, return the
// original record: repeating this deterministic query returns it again.
FailureOr<ArrayAttr> normalizeTensorNameViewHistory(
    ArrayAttr record, Type endpointType) {
  auto next = normalizeTensorNameViewHistoryOnce(record, endpointType);
  if (failed(next) || *next == record)
    return next;
  if (record.size() > std::numeric_limits<size_t>::max() / 3)
    return record;
  size_t remainingWork = 3 * record.size();
  ArrayAttr current = *next;
  while (current.size() <= remainingWork) {
    remainingWork -= current.size();
    next = normalizeTensorNameViewHistoryOnce(current, endpointType);
    if (failed(next))
      return record;
    if (*next == current)
      return current;
    current = *next;
  }
  return record;
}

namespace {

bool hasConsistentHistories(ArrayRef<ArrayAttr> records, Type endpointType) {
  for (ArrayAttr record : records) {
    switch (validateTensorNameHistory(record, endpointType)) {
    case TensorNameHistoryValidation::Valid:
    case TensorNameHistoryValidation::Unknown:
    case TensorNameHistoryValidation::Unsupported:
      break;
    case TensorNameHistoryValidation::InvalidEncoding:
    case TensorNameHistoryValidation::InvalidTransform:
    case TensorNameHistoryValidation::Discontinuous:
    case TensorNameHistoryValidation::StaleEndpoint:
      return false;
    }
  }
  return true;
}

} // namespace

Attribute TensorNameEntry::toAttrForResult(Value result) const {
  auto *context = result.getContext();
  std::optional<TensorNameEntry> canonical;
  const auto isTranspose = [](Attribute attr) {
    return cast<StringAttr>(cast<ArrayAttr>(attr)[0]).getValue() == "Transpose";
  };
  const auto adjacentTransposes = [&](Attribute left, Attribute right) {
    return isTranspose(left) && isTranspose(right);
  };
  for (auto [index, record] : llvm::enumerate(alternatives)) {
    auto transforms = record.getValue().drop_front();
    if (transforms.size() < 2)
      continue;
    if (std::adjacent_find(transforms.begin(), transforms.end(),
            adjacentTransposes) == transforms.end())
      continue;
    if (validateTensorNameHistory(record, result.getType()) !=
        TensorNameHistoryValidation::Valid)
      continue;

    SmallVector<Attribute> composed{record[0]};
    for (Attribute transform : transforms) {
      if (composed.size() > 1 &&
          adjacentTransposes(composed.back(), transform)) {
        TransposeTransform next(cast<ArrayAttr>(transform));
        auto mapping =
            composeAdjacentViews(cast<ArrayAttr>(composed.back()), next);
        assert(mapping && "expected adjacent, validated transposes");
        composed.pop_back();
        if (!isIdentityView(*mapping))
          composed.push_back(mapping->toAttr(context));
        continue;
      }
      composed.push_back(transform);
    }
    if (!canonical)
      canonical.emplace(*this);
    canonical->alternatives[index] = ArrayAttr::get(context, composed);
  }
  if (!canonical)
    return toAttr(context);
  canonicalizeAlternatives(canonical->alternatives);
  return canonical->toAttr(context);
}

TensorNameEntry validateRecordedTensorNameEntry(
    const TensorNameEntry &entry, Type endpointType) {
  if (!hasConsistentHistories(entry.getAlternatives(), endpointType))
    return TensorNameEntry::invalid();
  return entry;
}

TensorNameEntry mergeTensorNameEntries(const TensorNameEntry &first,
    const TensorNameEntry &second, Type endpointType) {
  const auto hasRecordedIdentity = [](const TensorNameEntry &entry) {
    return entry.getState() == TensorNameEntry::State::Known ||
           entry.getState() == TensorNameEntry::State::Unknown;
  };
  // The caller establishes equivalence. Unresolved mappings must survive this
  // union, even though view normalization cannot simplify those mappings.
  if (!endpointType || !hasRecordedIdentity(first) ||
      !hasRecordedIdentity(second))
    return TensorNameEntry::invalid();
  if (first.isLegacyEmptyResult() && second.isLegacyEmptyResult())
    return first;

  TensorNameEntry merged;
  merged.unknown = first.hasUnknown() || second.hasUnknown();
  merged.state = merged.unknown ? TensorNameEntry::State::Unknown
                                : TensorNameEntry::State::Known;
  // Entries already contain decoded records. Validate each distinct history
  // once and sort the union for publication.
  llvm::SmallDenseSet<ArrayAttr, 4> seen;
  for (const auto *entry : {&first, &second})
    for (ArrayAttr record : entry->alternatives)
      if (seen.insert(record).second)
        merged.alternatives.push_back(record);
  if (!hasConsistentHistories(merged.alternatives, endpointType))
    return TensorNameEntry::invalid();
  canonicalizeAlternatives(merged.alternatives);
  return merged;
}

TensorNameEntry getTensorNames(Value value) {
  auto attr = getTensorNameAttribute(value);
  return attr.invalid ? TensorNameEntry::invalid()
                      : TensorNameEntry::parse(attr.value);
}

TensorNameEntry getTensorNamesForInspection(Value value) {
  auto attr = getTensorNameAttribute(value);
  return attr.invalid ? TensorNameEntry::invalid()
                      : TensorNameEntry::parseForInspection(attr.value);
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

void TensorName::push_back(std::unique_ptr<Transform> transform) {
  if (auto *list = dyn_cast<ListTransform>(transform.get())) {
    for (auto &it : list->transforms) {
      push_back(std::move(it));
    }
    return;
  }
  transforms.push_back(std::move(transform));
}

Attribute TensorName::toAttr(MLIRContext *context) const {
  Attribute tnameAttr = StringAttr::get(context, llvm::Twine(name));
  if (!transforms.empty()) {
    SmallVector<Attribute> arrayAttr({tnameAttr});
    for (const auto &t : transforms)
      arrayAttr.push_back(t->toAttr(context));
    tnameAttr = ArrayAttr::get(context, arrayAttr);
  }
  return tnameAttr;
}

static LogicalResult setTensorNameAttribute(Value value, Attribute entry) {
  if (auto result = dyn_cast<OpResult>(value)) {
    MLIRContext *ctx = value.getContext();
    Operation *op = result.getOwner();
    unsigned idx = result.getResultNumber();

    SmallVector<Attribute> resultNames(
        op->getNumResults(), StringAttr::get(ctx));
    if (auto resultNamesAttr = op->getAttrOfType<ArrayAttr>("ResultNames")) {
      // The existing ResultNames array may have fewer entries than the op has
      // results (e.g. when a prior setTo only populated a subset, or the
      // attribute was carried from an op with a different result count).
      // Copy what we have and leave the rest as the default empty StringAttr.
      auto existing = resultNamesAttr.getValue();
      for (unsigned i = 0, e = std::min((unsigned)existing.size(),
                               (unsigned)resultNames.size());
          i < e; ++i)
        resultNames[i] = existing[i];
    }

    resultNames[idx] = entry;
    op->setAttr("ResultNames", ArrayAttr::get(ctx, resultNames));
    return success();
  }
  return failure();
}

LogicalResult setTensorNames(Value value, const TensorNameEntry &entry) {
  if (entry.getState() != TensorNameEntry::State::Known &&
      entry.getState() != TensorNameEntry::State::Unknown)
    return failure();
  return setTensorNameAttribute(value, entry.toAttrForResult(value));
}

LogicalResult TensorName::setTo(Value value) const {
  auto attr = toAttr(value.getContext());
  if (isa<ArrayAttr>(attr)) {
    auto entry = TensorNameEntry::parseForInspection(attr);
    if (entry.getState() == TensorNameEntry::State::Known)
      attr = entry.toAttrForResult(value);
  }
  return setTensorNameAttribute(value, attr);
}

void markTensorNamesWithMultiUseConflict(Value value) {
  while (value) {
    auto names = getTensorNames(value);
    if (!names.getAlternatives().empty()) {
      SmallVector<Attribute> records;
      if (names.hasUnknown())
        records.push_back(ArrayAttr::get(
            value.getContext(), {StringAttr::get(value.getContext(), "")}));
      for (ArrayAttr record : names.getAlternatives()) {
        TensorName name(record);
        bool marked =
            llvm::any_of(name.getTransforms(), [](Transform *transform) {
              return isa<MultiUseConflict>(transform);
            });
        SmallVector<Attribute> updated(record.getValue());
        if (!marked)
          updated.push_back(MultiUseConflict().toAttr(value.getContext()));
        records.push_back(ArrayAttr::get(value.getContext(), updated));
      }
      (void)setTensorNames(value,
          TensorNameEntry::parse(ArrayAttr::get(value.getContext(), records)));
      return;
    }
    if (names.blocksSingleNameFallback(/*allowEmptyResultName=*/true))
      return;
    Operation *producer = value.getDefiningOp();
    if (!producer || producer->getNumResults() != 1 ||
        producer->getNumOperands() != 1)
      return;
    value = producer->getOperand(0);
  }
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
