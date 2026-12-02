// Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

#include <algorithm>
#include <iterator>
#include <limits>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/SmallVectorExtras.h>
#include <memory>
#include <mlir/Dialect/Utils/ReshapeOpsUtils.h>
#include <mlir/IR/BuiltinTypes.h>
#include <mlir/IR/TypeUtilities.h>
#include <numeric>
#include <optional>
#include <utility>

#include "src/Dialect/ONNX/ONNXOps/OpHelper.hpp"
#include "src/Dialect/ONNX/TensorName.hpp"
#include "src/Dialect/ONNX/TensorNameCast.hpp"
#include "src/Dialect/ONNX/TensorNameDetail.hpp"

using namespace mlir;

namespace onnx_mlir {

namespace {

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
  if (!tensor_name::isTransformRecord(suffix)) {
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
  tensor_name::canonicalizeAlternatives(result.alternatives);
  return result;
}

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
  tensor_name::canonicalizeAlternatives(canonical->alternatives);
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
  tensor_name::canonicalizeAlternatives(merged.alternatives);
  return merged;
}

} // namespace onnx_mlir
