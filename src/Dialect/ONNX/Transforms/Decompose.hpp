/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===----------- ONNXDecompose.cpp - ONNX High Level Rewriting ------------===//
//
// Copyright 2019-2024 The IBM Research Authors.
//
// =============================================================================
//
// This file implements a set of rewriters to decompose an ONNX operation into
// composition of other ONNX operations.
//
// This pass is applied before any other pass so that there is no need to
// implement shape inference for the decomposed operation. Hence, it is expected
// that there is no knowledge about tensor shape at this point.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_DECOMPOSE_H
#define ONNX_MLIR_DECOMPOSE_H

#include "mlir/IR/PatternMatch.h"
#include "src/Dialect/ONNX/Transforms/DecomposeLSTM.hpp"

namespace onnx_mlir {

// Communication channel between the ConvTranspose decomposition passes
// (DecomposeONNXToONNXPass / ONNXHybridTransformPass) and the DRR-invoked
// native helper `decomposeIntoPhasedConvs`. A DRR NativeCodeCall cannot take a
// runtime pass option, so the pass copies its option here before applying
// patterns. Defined in Decompose.cpp (OMONNXRewrite) on purpose so the rewrite
// libraries do not need to link OMCompilerOptions
extern bool separatePhasedConvsForConvTransposeActive;

// Same communication channel as above, for the
// enable-convtranspose-depthtospace option. When true, the phased
// ConvTranspose decomposition emits a DepthToSpace (DCR) as its final
// interleave instead of Reshape/Transpose/Reshape. Defined in Decompose.cpp.
extern bool convTransposeDepthToSpaceActive;

// Same communication channel as above, for the convert-convtranspose-to-resize
// option. When true, a nearest-neighbor upsampling ConvTranspose is kept out of
// the phased-Conv decomposition so it can be rewritten to onnx.Resize. Defined
// in Decompose.cpp.
extern bool convTransposeToResizeActive;

// True, when a com.microsoft.GroupQueryAttention local_window_size is so big
// that it actually covers everything and is equivalent to not specifying it
// (-1).
bool gqaWindowNeverBinds(mlir::Operation *op, int64_t maskSeqLen);

// causal defaults to 1. False when the node is explicitly non-causal, or when
// the attribute is present but not an integer and so says nothing.
bool gqaIsCausal(mlir::Operation *op);

// sliding_window_cache defaults to 0: cache slot i holds token i. False for a
// cache that rotates, which every linear addressing of the cache would misread.
bool gqaHasLinearCacheLayout(mlir::Operation *op);

// smooth_softmax adds a term to the softmax denominator. It has no spec
// default, so an absent attribute is off.
bool gqaHasSmoothSoftmax(mlir::Operation *op);

// True for any of the quantized KV-cache spellings: a k_quant_type or
// v_quant_type that is not NONE, or the presence of kv_cache_bit_width, which
// is only meaningful for a quantized cache.
bool gqaHasQuantizedKVCache(mlir::Operation *op);

// Populate the Microsoft GroupQueryAttention decomposition independently of
// the rest of the ONNX decomposition pattern set.
void populateDecomposeGroupQueryAttentionPattern(
    mlir::RewritePatternSet &patterns, bool enableUint16CacheSlotRewrite,
    mlir::PatternBenefit benefit = 1);

// Exports the DecomposeONNXToONNXPass patterns. They are all plain rewrite
// patterns that can be used with any PatternRewriter, not conversion patterns.
void getDecomposeONNXToONNXPatterns(mlir::RewritePatternSet &patterns,
    bool enableConvTransposeDecompose,
    bool enableConvTransposeDecomposeToPhasedConv,
    bool enableConvTranspose1dDecomposeToPhasedConv,
    bool enableInstanceNormDecompose, bool enableGroupNormDecompose,
    bool enableMatmulNBitsDecompose, bool enableGroupQueryAttentionDecompose,
    bool enableSplitToSliceDecompose, bool enableConcatFuse,
    bool enableLstmSeqDecompose = false, bool enableReduceL2Decompose = true,
    bool disableGenericDecompositions = false, bool enableGatherToSlice = true,
    bool enableHardSwishDecompose = true,
    bool enableDepthToSpaceDecompose = false,
    bool enableGQAUint16CacheSlotRewrite = false,
    bool enableConvTransposeToResize = false, bool enableLstmDecompose = false,
    LSTMDecompositionPredicate lstmDecompositionPredicate = {});

void populateDecomposeCausalConvWithStatePattern(
    mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));
void populateDecomposeCumProdPattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));
void populateDecomposeLinearAttentionPattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));
void populateStaticScanToLoopPattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));
void populateDecomposeSwiGLUPattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));
void populateDecomposeSwishPattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));
void populateDecomposeTensorScatterPattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));

// Decompose onnx.DepthToSpace (DCR and CRD) into Reshape/Transpose/Reshape
void populateDecomposeDepthToSpacePattern(mlir::RewritePatternSet &patterns,
    mlir::PatternBenefit benefit = mlir::PatternBenefit(1));

// Decompose ConvTranspose (phased) into Conv + DepthToSpace
void populateConvTransposeToConvDepthToSpacePatterns(
    mlir::RewritePatternSet &patterns);

#ifdef ONNX_MLIR_ENABLE_STABLEHLO
void populateDecomposingONNXBeforeStablehloPatterns(
    mlir::RewritePatternSet &patterns, mlir::MLIRContext *ctx);
#endif

} // namespace onnx_mlir
#endif
