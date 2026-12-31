/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ ONNXHybridTransformPass.cpp -----------------------===//
//
// Hybrid ONNX transformation pass that combines conversion patterns for
// shape inference, canonicalization, constant propagation, and decomposition.
//
// Note that the decomposition patterns are applied "best effort" with a greedy
// rewrite, not a partial conversion with "legalization" to ensure that every
// decomposable op is decomposed.
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"

#include "src/Dialect/ONNX/ONNXOps.hpp"
#include "src/Dialect/ONNX/Transforms/ConstProp.hpp"
#include "src/Dialect/ONNX/Transforms/ConvOpt.hpp"
#include "src/Dialect/ONNX/Transforms/Decompose.hpp"
#include "src/Dialect/ONNX/Transforms/DeferredFoldable.hpp"
#include "src/Dialect/ONNX/Transforms/LegalizeQuarkQuantizedOps.hpp"
#include "src/Dialect/ONNX/Transforms/Recompose.hpp"
#include "src/Dialect/ONNX/Transforms/ShapeInference.hpp"
#include "src/Interface/ShapeInferenceOpInterface.hpp"
#include "src/Pass/Passes.hpp"

#include <iterator>

using namespace mlir;
using namespace onnx_mlir;

namespace onnx_mlir {
#define GEN_PASS_DEF_ONNXHYBRIDTRANSFORMPASS
#include "src/Dialect/ONNX/Transforms/Passes.h.inc"
} // namespace onnx_mlir

namespace {

// The pass combines patterns for shape inference and other ONNX-to-ONNX
// transforms.
//
// Suboptions make it possible to disable some transforms, e.g.,
// --onnx-hybrid-transform="canonicalization=false constant-propagation=false"
//
// Shape inference is done with patterns top down so shape
// inference cascades through the ops from the graph's inputs to outputs, and
// recursively into subgraphs. Ops with subgraphs, namely if/loop/scan, are
// matched by the first pattern before the pass recurses into the subgraph. The
// recursive subgraph pass ends with the ONNXYieldOp whose pattern reruns shape
// inference for the parent if/loop/scan op. The effect is that the 2 or 3 runs
// of the parent if/loop/scan op accomplish two phases of shape propagation to
// and from the subgraph(s): The first run propagates input shapes from the
// parent op to the subgraph(s) and the last run(s) propagate(s) result shapes
// from the subgraph(s) to the parent op.
//
// The default values of max-num-rewrites-offset and max-num-rewrites-multiplier
// were calibrated to the model https://huggingface.co/xlnet-large-cased
// which has 1882 func ops and needs config.maxNumRewrites > 232 to converge.
struct ONNXHybridTransformPass
    : public onnx_mlir::impl::ONNXHybridTransformPassBase<
          ONNXHybridTransformPass> {
  using Base::Base;
  FrozenRewritePatternSet patterns;

  ONNXHybridTransformPass(const ONNXHybridTransformPass &pass)
      : Base(pass), patterns(pass.patterns) {
    copyOptionValuesFrom(&pass);
  }

  LogicalResult initialize(MLIRContext *context) override {
    if (quarkQuantizedOpsLegalization)
      // Quark legalization needs to consume the Cast before constant folding.
      configureConstPropONNXToONNXPass(/*roundFPToInt=*/false,
          /*expansionBound=*/-1, /*disabledPatterns=*/{"CastofConst"},
          /*constantPropIsDisabled=*/false);
    patterns = buildPatterns(context);
    return success();
  }

  FrozenRewritePatternSet buildPatterns(MLIRContext *context) {
    RewritePatternSet cumulativePatterns(context);

    if (shapeInference) {
      getShapeInferencePatterns(cumulativePatterns);
    }

    if (quarkQuantizedOpsLegalization) {
      getLegalizeQuarkQuantizedOpsPatterns(cumulativePatterns);
    }

    if (canonicalization) {
      // canonicalization (copied from mlir/lib/Transforms/Canonicalizer.cpp)
      for (auto *dialect : context->getLoadedDialects()) {
        dialect->getCanonicalizationPatterns(cumulativePatterns);
      }
      for (RegisteredOperationName op : context->getRegisteredOperations()) {
        // Since we are manipulating ONNXCastOp's, disable any canonicalization
        // for it.
        if (quarkQuantizedOpsLegalization && op.getStringRef() == "onnx.Cast") {
          continue;
        }

        if (!enableGAPToReduceMean &&
            op.getStringRef() == "onnx.GlobalAveragePool") {
          continue;
        }
        op.getCanonicalizationPatterns(cumulativePatterns, context);
      }

      if (isQDQDataMovementCanonicalizationEnabled())
        populateQDQDataMovementCanonicalizationPatterns(cumulativePatterns);
      if (isPositiveAxisCanonicalizationEnabled())
        populateONNXPositiveAxisCanonicalizationPatterns(cumulativePatterns);
    }

    if (constantPropagation) {
      getConstPropONNXToONNXPatterns(cumulativePatterns, qdqConstProp,
          quantConstFold, /*maxLoopUnrollCount=*/64, dequantConstFold,
          dequantConstFoldWeights);
    }

    if (decomposition) {
      getDecomposeONNXToONNXPatterns(cumulativePatterns,
          enableConvTransposeDecompose,
          enableConvTransposeDecomposeToPhasedConv,
          enableConvTranspose1dDecomposeToPhasedConv,
          enableInstanceNormDecompose, enableGroupNormDecompose,
          enableMatmulNBitsDecompose, enableGroupQueryAttentionDecompose,
          enableSplitToSliceDecompose, enableConcatFuse, enableLstmSeqDecompose,
          enableReduceL2Decompose,
          /*disableGenericDecompositions=*/false, enableGatherToSlice,
          enableHardSwishDecompose, enableDepthToSpaceDecompose,
          enableGQAUint16CacheSlotRewrite, enableConvTransposeToResize,
          enableLstmDecompose, /*lstmDecompositionPredicate=*/{},
          enableSeluDecompose);

      if (enableSpaceToDepthDecompose)
        populateDecomposeSpaceToDepthPattern(cumulativePatterns);

#ifdef ONNX_MLIR_ENABLE_STABLEHLO
      if (target == "stablehlo") {
        populateDecomposingONNXBeforeStablehloPatterns(
            cumulativePatterns, context);
      }
#endif
    }

    if (recomposition) {
      getRecomposeONNXToONNXPatterns(cumulativePatterns,
          enableRotaryEmbeddingRecompose,
          enableReduceL2Recompositions &&
              !(decomposition && enableReduceL2Decompose),
          enableDepthToSpaceDecompose, enableReluHardSigmoidRecomposition,
          enableInitializerBackedHardSwish);
    }

    return FrozenRewritePatternSet(std::move(cumulativePatterns));
  }

  void runOnOperation() override {
    func::FuncOp f = getOperation();
    Region &body = f.getBody();
    onnx_mlir::separatePhasedConvsForConvTransposeActive =
        this->enableSeparatePhasedConvsForConvTranspose.getValue();
    onnx_mlir::convTransposeDepthToSpaceActive =
        this->enableConvTransposeDecomposeToDepthToSpace.getValue();
    onnx_mlir::convTransposeToResizeActive =
        this->enableConvTransposeToResize.getValue();

    GreedyRewriteConfig config;
    config.setUseTopDownTraversal(true);
    if (maxNumRewritesOffset == -1) {
      config.setMaxNumRewrites(GreedyRewriteConfig::kNoLimit);
    } else {
      // Count all ops reachable from the function body, including ops inside
      // loop/if sub-regions.  Loop unrolling moves sub-region ops to the top
      // level, so the budget must account for them to avoid false convergence
      // failures on models with unrollable loops.
      int64_t numOps = 0;
      body.walk([&](Operation *) { ++numOps; });
      config.setMaxNumRewrites(
          maxNumRewritesOffset + maxNumRewritesMultiplier * numOps);
    }
    ControlFlowRewriteListener controlFlowListener;
    config.setListener(&controlFlowListener);
    auto converged =
        applyPatternsThenFormDeferredExpressions(f, patterns, config);
    if (failed(converged)) {
      f.emitError("onnx-hybrid-transform did not converge while forming "
                  "deferred expressions");
      return signalPassFailure();
    }
    if (!*converged)
      llvm::errs() << "\nWarning: onnx-hybrid-transform didn't converge with "
                   << "max-num-rewrites-offset="
                   << maxNumRewritesOffset.getValue() << ", "
                   << "max-num-rewrites-multiplier="
                   << maxNumRewritesMultiplier.getValue() << "\n\n";

    if (failed(controlFlowListener.materializeStructuralInitializers(body)))
      return signalPassFailure();
    if (shapeInference)
      inferFunctionReturnShapes(f);
  }
}; // namespace

} // namespace
