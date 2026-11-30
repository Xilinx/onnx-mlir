/*
 * SPDX-License-Identifier: Apache-2.0
 */

//===------------------ OnnxToMlirPasses.hpp ------------------------------===//
//
// Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
// affiliates
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_ONNX_TO_MLIR_PASSES_H
#define ONNX_MLIR_ONNX_TO_MLIR_PASSES_H

#include "src/Compiler/CompilerOptionEnums.hpp"
#include "src/Pass/Passes.hpp"
#include <string>

namespace mlir {
class ModuleOp;
class OpPassManager;
class PassManager;
} // namespace mlir

namespace onnx_mlir {

struct OnnxToMlirOptions {
  ONNXHybridTransformPassOptions hybrid;
  bool enableRemoveDqQAroundOp = false;
  bool enableRemoveBinary = false;
  bool enableFusePadIntoAvgpool = false;
  bool enableXMCPasses = false;
  bool enableReluHardSigmoidRecomposition = true;
  // Leave the DisposablePool open after scrubbing, so that later passes can
  // still build views of existing constants (reshape, transpose) without
  // copying them. Attributes created from then on are DisposableElementsAttr
  // and are not scrubbed, so only set this if the module's consumers accept
  // them and nothing scrubs or garbage collects the pool again.
  bool keepDisposablePoolOpen = false;
  // Keep packed int4/uint4 constants with at least this many elements as
  // DisposableElementsAttr when scrubbing, so they are only unpacked when
  // something reads them. A negative value keeps none. The consumers of the
  // module must then accept DisposableElementsAttr for these constants.
  int64_t preservePackedInt4MinElements = -1;
  // Keep the constants for which this returns true as DisposableElementsAttr
  // when scrubbing, whatever their element type. It is given the op that holds
  // the attribute. The consumers of the module must accept
  // DisposableElementsAttr for those constants, so the client should only
  // select the constants that it knows its passes can handle.
  DisposablePool::PreservePredicate preserveDisposableConstant;

  bool disableBatchNormDecompose = false;
  // Reshape-family canonicalization (Flatten/Squeeze/Unsqueeze -> Reshape).
  bool enableReshapeCanonicalization = true;
  // Negative axis/axes canonicalization when rank is known.
  bool enablePositiveAxisCanonicalization = true;
  bool enableExpandCanonicalization = false;
  bool enableCastDataMovementPatterns = true;
  bool enableKeepdimsCanonicalization = false;
  bool enableGatherElementsTileCanonicalization = true;
  bool enableElementwiseOperandRankCanonicalization = false;
  bool enableXFEONNXOpsetVerifier = true;
  bool enableUnsafeFPMathOptimizations = true;
  bool enableUnsafeQuantizationOptimizations = true;
  bool enableApproximateLpPoolDecomposition = false;
  bool enableQDQDataMovementCanonicalization = false;
  bool enableONNXHybridPass = true;
  bool enableConvOptPass = true;
  bool enableSimdDataLayout = false;
  bool disableSimdOption = false;

  bool enableMatmulAddFusion = true;
  bool enableMatmulToConv = false;
  bool enableHoistGatherAboveLayerNorm = false;
  bool enableRemovePairsReshape = false;

  int onnxOpTransformThreshold = 3;
  bool onnxOpTransformReport = false;
  int repeatOnnxTransform = 0;
  unsigned instrumentControlBits = 0;
  std::string instrumentOps;
  std::string instrumentSignatures = "NONE";
  std::string instrumentOnnxNode = "NONE";
  ProfileIRs profileIR = ProfileIRs::None;
  InstrumentStages instrumentStage = InstrumentStages::Onnx;
};

void addONNXToMLIRPasses(mlir::PassManager &pm, bool targetCPU,
    bool donotScrubDisposableElementsAttr = false, OnnxToMlirOptions opts = {});

void addXmcMlirPasses(mlir::OpPassManager &pm, OnnxToMlirOptions opts = {});
} // namespace onnx_mlir

#endif
