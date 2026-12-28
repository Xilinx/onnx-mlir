/*
 * SPDX-License-Identifier: Apache-2.0
 */

//====------ ONNXToTOSACommon.hpp - ONNX dialects to TOSA lowering --------===//
//
// Copyright 2020 The TensorFlow Authors. All Rights Reserved.
// Copyright (c) 2021 Arm Limited.
// Copyright (c) 2022-2026 Advanced Micro Devices, Inc.
//
// =============================================================================
//
// This file contains common code shared by the functions performing the
// lowering to the TOSA dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/MLIRContext.h"

#include "src/Conversion/ONNXToTOSA/ONNXToTOSACommon.hpp"
#include "src/Conversion/ONNXToTOSA/ONNXToTOSALegalizeUtils.hpp"

using namespace mlir;

namespace onnx_mlir {
namespace tosa {

void replaceOpPreservingResultNames(ConversionPatternRewriter &rewriter,
    Operation *source, ValueRange endpoints) {
  assert(source->getNumResults() == endpoints.size());
  if (auto names = source->getAttrOfType<ArrayAttr>("ResultNames")) {
    for (auto [result, endpoint, name] :
        llvm::zip(source->getResults(), endpoints, names)) {
      Operation *owner = endpoint.getDefiningOp();
      assert(owner && owner->getNumResults() == 1);
      if (result.getType() != endpoint.getType() ||
          owner->hasAttr("ResultNames"))
        continue;
      rewriter.modifyOpInPlace(owner, [&] {
        owner->setAttr("ResultNames", rewriter.getArrayAttr({name}));
      });
    }
  }
  rewriter.replaceOp(source, endpoints);
}

LogicalResult checkStaticTensorShapes(
    Operation *op, PatternRewriter &rewriter) {
  auto isStatic = [](Type type) {
    auto tensorType = dyn_cast<TensorType>(type);
    return !tensorType || tensorType.hasStaticShape();
  };
  if (!llvm::all_of(op->getOperandTypes(), isStatic) ||
      !llvm::all_of(op->getResultTypes(), isStatic))
    return rewriter.notifyMatchFailure(
        op, "All operands and results require static tensor shapes");
  return success();
}

LogicalResult checkStaticRankBroadcast(
    Operation *op, PatternRewriter &rewriter) {
  // equalizeRanks leaves all values unchanged if any of them is unranked.
  if (llvm::any_of(op->getOperandTypes(),
          [](Type type) { return isa<UnrankedTensorType>(type); }))
    return success();

  int64_t maxRank = 0;
  for (Type type : op->getOperandTypes())
    if (auto tensorType = dyn_cast<RankedTensorType>(type))
      maxRank = std::max(maxRank, tensorType.getRank());
  if (llvm::any_of(op->getOperandTypes(), [&](Type type) {
        auto tensorType = dyn_cast<RankedTensorType>(type);
        return tensorType && tensorType.getRank() < maxRank &&
               !tensorType.hasStaticShape();
      }))
    return rewriter.notifyMatchFailure(
        op, "Operands broadcast to a higher rank require static shapes");
  return success();
}

SmallVector<Value, 4> equalizeRanks(ValueRange values,
    llvm::function_ref<Value(Value, ArrayRef<int64_t>)> reshape) {
  SmallVector<Value, 4> result(values.begin(), values.end());
  if (llvm::any_of(values, [](Value value) {
        return !cast<ShapedType>(value.getType()).hasRank();
      }))
    return result;

  int64_t maxRank = 0;
  for (Value value : values)
    maxRank = std::max(maxRank, cast<ShapedType>(value.getType()).getRank());

  for (Value &value : result) {
    auto type = cast<ShapedType>(value.getType());
    if (type.getRank() == maxRank)
      continue;
    SmallVector<int64_t> shape(maxRank - type.getRank(), 1);
    llvm::append_range(shape, type.getShape());
    value = reshape(value, shape);
  }
  return result;
}

SmallVector<Value, 4> equalizeRanks(
    const OnnxBuilder &builder, ValueRange values) {
  return equalizeRanks(values, [&](Value value, ArrayRef<int64_t> shape) {
    return builder.reshape(value, shape);
  });
}

void equalizeRanks(const OnnxBuilder &builder, Value &lhs, Value &rhs) {
  auto values = equalizeRanks(builder, {lhs, rhs});
  lhs = values[0];
  rhs = values[1];
}

static int64_t multiplyDims(llvm::ArrayRef<int64_t> dims, int64_t res = 1) {
  for (auto dim : dims) {
    if (ShapedType::isDynamic(dim)) {
      return ShapedType::kDynamic;
    }
    res = res * dim;
  }
  return res;
}

static int64_t countDynamicDims(llvm::ArrayRef<int64_t> dims) {
  int64_t count = 0;
  for (auto dim : dims)
    if (ShapedType::isDynamic(dim))
      ++count;
  return count;
}

// Lowers Gather operators to a sequence of TOSA ops.
// This Code is mostly the same as TF to TOSA.
std::optional<Value> convertGatherOp(PatternRewriter &rewriter, Location loc,
    Value resultValue, Value inputValue, Value indicesValue, int32_t batchDims,
    int32_t axis) {

  MultiDialectBuilder<TosaBuilder, OnnxBuilder> create(rewriter, loc);

  auto resultType = dyn_cast<ShapedType>(resultValue.getType());
  auto inputType = dyn_cast<RankedTensorType>(inputValue.getType());
  auto indicesType = dyn_cast<RankedTensorType>(indicesValue.getType());

  if (!resultType || !inputType || !indicesType ||
      !resultType.hasStaticShape() || !inputType.hasStaticShape() ||
      !indicesType.hasStaticShape())
    return std::nullopt;

  // batchDims indicates the number of batch dimensions in input and
  // indices axis indicates the axis at which the gather indexing is
  // applied.  axis must be >= batch_dims.  When axis is equal to
  // batch_dims, the right-most batch dimension disappears.
  //
  // N: number of batches
  // Computed as product of input.shape[0:batch_dims-1]
  //
  // W: number of indices in each batch
  // Computed as product of indices.shape[batch_dims:]
  //
  // K: range of each index
  // Computed as  input.shape[axis:axis+rank(indices)-1]
  //
  // C: number of channels for each index
  // Computed as:  LeftChannels * RightChannels:
  // product(input.shape[batch_dims:axis]) * product(input.shape[axis+1:])
  //
  // The input tensor needs to be transposed, then reshaped to move the
  // dimensions into [N, K, C] order.
  //
  // The dimensions of the input input[] tensor are grouped in the following
  // order to begin with:
  //
  //  [Batch, LeftChannels, Indices, RightChannels]
  //  |-----||------------||-------||-------------|
  //     N         C_l         K          C_r
  //
  // Where Batch (N), Indices (K) can be one or more dimensions in size,
  // while LeftChannels and RightChannels represent the group of data channels
  // (C) to the left and right (C_l, C_r) of the indices; the sum of these two
  // is one or more dimensions in size, but either one may be zero depending
  // on how axis was specified by the caller.
  //
  // The resulting tensor will look like:
  //
  //  [Batch, Indices, LeftChannels, RightChannels]
  //  |-----||-------||---------------------------|
  //     N       K                 C
  //
  // The indices tensor simply needs a reshape to flatten all of the
  // batch dimensions (N) together and flatten all of the indices (W)
  // together.
  //
  // Then do the tosa.GATHER
  //
  // output[N,W,C] = tosa.GATHER(values[N,K,C], indices[N,W])
  //
  // Finally, the resulting tensor will have shape [N, W, C], where C is a
  // flattened version of [LeftChannels, RightChannels].  We need to reshape
  // to unflatten to:
  //
  //  [N, W, LeftChannels, RightChannels]
  //
  // and finally transpose back to the output shape
  //
  //  [Batch, LeftChannels, Non-Batch-Indices, RightChannels]

  size_t inputRank = inputType.getShape().size();
  size_t indicesRank = indicesType.getShape().size();

  ArrayRef<int64_t> inputShape = inputType.getShape();
  ArrayRef<int64_t> indicesShape = indicesType.getShape();

  if (!((size_t)batchDims <= indicesRank)) {
    (void)rewriter.notifyMatchFailure(
        loc, "batch_dims must be <= indices_rank for a valid gather op");
    return std::nullopt;
  }

  if (!(axis >= batchDims)) {
    (void)rewriter.notifyMatchFailure(
        loc, "axis must be >= batch_dims for a valid gather op");
    return std::nullopt;
  }

  // onnx allows i64 indices (specification extended by i16), but tosa does not.
  if (!indicesType.getElementType().isInteger(32)) {
    indicesValue = create.onnx.cast(indicesValue, rewriter.getI32Type());
    indicesType = cast<RankedTensorType>(indicesValue.getType());
  }

  // Sizes for each of these fields.
  SmallVector<int64_t> inputBatch, inputIndices, inputLeftChannels,
      inputRightChannels;

  // Dimension indices for each of these fields.
  SmallVector<int32_t> inputIdxBatch, inputIdxIndices, inputIdxLeftChannels,
      inputIdxRightChannels;

  // Read through the input tensor dimensions left-to-right and extract the
  // different fields.
  for (int i = 0; i < (int)inputRank; i++) {
    // When batch_dims == axis, the batch dimension gets replaced.
    if (i < batchDims && i < axis) {
      inputBatch.push_back(inputShape[i]);
      inputIdxBatch.push_back(i);
    } else if (i < axis) {
      inputLeftChannels.push_back(inputShape[i]);
      inputIdxLeftChannels.push_back(i);
    } else if (i < (axis + 1)) {
      inputIndices.push_back(inputShape[i]);
      inputIdxIndices.push_back(i);
    } else {
      inputRightChannels.push_back(inputShape[i]);
      inputIdxRightChannels.push_back(i);
    }
  }

  // Calculate N, K, W, C
  int64_t N = multiplyDims(inputShape.take_front(batchDims));
  int64_t W =
      multiplyDims(indicesShape.slice(batchDims, indicesRank - batchDims));
  int64_t K = inputShape[axis];

  int64_t C = multiplyDims(inputShape.slice(batchDims, axis - batchDims));
  C = multiplyDims(inputShape.slice(axis + 1, inputRank - axis - 1), C);

  /////////////////////////////////////////////
  // Build up the input transpose operator
  SmallVector<int32_t> inputTransposePerm;

  // Batch
  inputTransposePerm.append(inputIdxBatch);

  // Indices
  inputTransposePerm.append(inputIdxIndices);

  // LeftChannels
  inputTransposePerm.append(inputIdxLeftChannels);

  // RightChannels
  inputTransposePerm.append(inputIdxRightChannels);

  /////////////////////////////////////////////
  // Build up the result reshape, in prepration for transpose
  // [N, W, C] -> [ Batch, Indices, LeftChannels, RightChannels ]
  SmallVector<int64_t> resultReshapeShape;

  // Indices
  // Use llvm::transform because range is an ArrayRef
  llvm::transform(indicesShape, std::back_inserter(resultReshapeShape),
      [](int64_t indiceDim) { return indiceDim; });

  // Left channels
  resultReshapeShape.append(inputLeftChannels);

  // Right channels.  But remove the axis dimension.
  resultReshapeShape.append(inputRightChannels);

  /////////////////////////////////////////////
  // Build up the result transpose operator.
  SmallVector<int32_t> resultTransposePerm;

  // Batch dimensions
  for (int i = 0; i < batchDims; i++) {
    resultTransposePerm.push_back(i);
  }

  // LeftChannels
  for (int i = 0; i < (int)inputLeftChannels.size(); i++) {
    resultTransposePerm.push_back(i + indicesType.getShape().size());
  }

  // Indices (remainder of dimensions after batch).
  for (int i = batchDims; i < (int)(indicesType.getShape().size()); i++) {
    resultTransposePerm.push_back(i);
  }

  // RightChannels, coming from after both the Indices and LeftChannels.
  for (int i = 0; i < (int)inputRightChannels.size(); i++) {
    resultTransposePerm.push_back(
        i + indicesType.getShape().size() + inputLeftChannels.size());
  }

  SmallVector<int64_t> tosaValuesShape = {N, K, C};
  SmallVector<int64_t> tosaIndicesShape = {N, W};

  // Begin of rewrite.

  SmallVector<int64_t> inputTransposePermI64(
      inputTransposePerm.begin(), inputTransposePerm.end());
  auto inputTransposeOp =
      create.onnx.transposeInt64(inputValue, inputTransposePermI64);

  if (countDynamicDims(tosaValuesShape) > 1) {
    return (void)rewriter.notifyMatchFailure(loc,
               "only one dynamic dimension allowed when reshaping indices "
               "values."),
           std::nullopt;
  }

  auto tosaValuesReshapeOp =
      create.onnx.reshape(inputTransposeOp, tosaValuesShape);

  if (countDynamicDims(tosaIndicesShape) > 1) {
    return (void)rewriter.notifyMatchFailure(loc,
               "only one dynamic dimension allowed when reshaping indices"),
           std::nullopt;
  }

  auto tosaIndicesReshapeOp =
      create.onnx.reshape(indicesValue, tosaIndicesShape);

  Value tosaGatherOp = CreateOpAndInfer<mlir::tosa::GatherOp>(rewriter, loc,
      RankedTensorType::get(llvm::SmallVector<int64_t>(3, ShapedType::kDynamic),
          resultType.getElementType()),
      tosaValuesReshapeOp, tosaIndicesReshapeOp);

  if (countDynamicDims(resultReshapeShape) > 1) {
    return (void)rewriter.notifyMatchFailure(loc,
               "only one dynamic dimension allowed when reshaping result."),
           std::nullopt;
  }

  Value tosaResultReshapeOp =
      create.onnx.reshape(tosaGatherOp, resultReshapeShape);

  SmallVector<int64_t> resultTransposePermI64(
      resultTransposePerm.begin(), resultTransposePerm.end());
  return create.onnx.transposeInt64(
      tosaResultReshapeOp, resultTransposePermI64);
}

// Lowers ReduceMean to a sequence of TOSA ops.
std::optional<Value> convertReduceMeanOp(PatternRewriter &rewriter,
    Operation *op, TosaBuilder &tosaBuilder, RankedTensorType output_type,
    Value input_value, ElementsAttr axes_elems, bool keep_dims) {
  // reduce_mean is lowered as followed:
  // op1 = reduce_sum(input)
  // op2 = mul(op1, 1.0 / num_elements_on_reduced_axis)

  RankedTensorType input_type =
      dyn_cast<RankedTensorType>(input_value.getType());
  if (!input_type)
    return std::nullopt;

  bool input_is_qtype =
      isa<mlir::quant::UniformQuantizedType>(input_type.getElementType());
  bool output_is_qtype =
      isa<mlir::quant::UniformQuantizedType>(output_type.getElementType());

  if (input_is_qtype != output_is_qtype) {
    op->emitOpError("ConvertReduceSumOp: input/output tensor should "
                    "be all quantized or all floating-point.");
    return std::nullopt;
  }

  // Only supports float type mean() if it's non-quantized
  if (!input_is_qtype && !isa<mlir::FloatType>(output_type.getElementType())) {
    op->emitWarning(
        "Failed convertReduceMean: input unquantized type but output element "
        "not FloatType!");
    return std::nullopt;
  }

  int64_t input_rank = input_type.getRank();
  int64_t num_elems_on_reduced_axis = 1;
  for (int i = 0; i < axes_elems.getNumElements(); i++) {
    int64_t axis_val = axes_elems.getValues<mlir::IntegerAttr>()[i].getInt();
    if (axis_val < 0)
      axis_val += input_rank;
    num_elems_on_reduced_axis *= input_type.getShape()[axis_val];
  }
  double div_scale = 1.0 / static_cast<double>(num_elems_on_reduced_axis);

  double input_scale = 1.0f;
  double output_scale = 1.0f;
  int64_t input_zp = 0;
  int64_t output_zp = 0;
  mlir::Type reduce_element_type = input_type.getElementType();

  if (input_is_qtype) {
    auto input_qtype =
        cast<mlir::quant::UniformQuantizedType>(input_type.getElementType());
    auto output_qtype =
        cast<mlir::quant::UniformQuantizedType>(output_type.getElementType());

    // Combine 'div_scale' as part of output rescale
    output_scale = div_scale * input_qtype.getScale() / output_qtype.getScale();

    input_zp = input_qtype.getZeroPoint();
    output_zp = output_qtype.getZeroPoint();
    reduce_element_type = rewriter.getI32Type();
  }

  auto val = convertReduceOpCommon<mlir::tosa::ReduceSumOp>(rewriter, op,
      output_type, input_value, axes_elems, keep_dims, reduce_element_type,
      input_is_qtype, input_scale, input_zp, output_scale, output_zp);

  if (!val.has_value())
    return std::nullopt;

  if (!input_is_qtype) {
    Value div_const = tosaBuilder.getSplattedConst(
        div_scale, output_type.getElementType(), output_type.getRank());
    OnnxBuilder onnxBuilder(rewriter, op->getLoc());
    return onnxBuilder.mul(val.value(), div_const);
  }

  return val;
}
} // namespace tosa
} // namespace onnx_mlir
