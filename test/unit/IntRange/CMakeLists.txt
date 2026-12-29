# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.

add_onnx_mlir_unittest(TestIntRangeInterface
  TestIntRangeInterface.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  MLIRAnalysis
  MLIRParser
  )

add_onnx_mlir_unittest(TestForwardIntRangeAnalysis
  TestForwardIntRangeAnalysis.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  MLIRAnalysis
  MLIRParser
  )

add_onnx_mlir_unittest(TestBackwardIntRangeInterface
  TestBackwardIntRangeInterface.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  )

add_onnx_mlir_unittest(TestBackwardIntRangeAnalysis
  TestBackwardIntRangeAnalysis.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  MLIRAnalysis
  MLIRParser
  )
