# SPDX-License-Identifier: Apache-2.0
# Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
# affiliates

add_onnx_mlir_unittest(TestTensorNameDecoding
  TestTensorNameDecoding.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  MLIRParser
  )

add_onnx_mlir_unittest(TestNamePreservingRewriteDriver
  TestNamePreservingRewriteDriver.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  OMONNXRewrite
  MLIRParser
  )

add_onnx_mlir_unittest(TestTensorNameTransform
  TestTensorNameTransform.cpp

  LINK_LIBS PRIVATE
  OMONNXOps
  )
