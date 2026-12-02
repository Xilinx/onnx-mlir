# SPDX-License-Identifier: Apache-2.0

add_onnx_mlir_unittest(TestNamePreservingRewriteDriver
  TestNamePreservingRewriteDriver.cpp

  LINK_LIBS PRIVATE
  OMShapeInferencePass
  MLIRParser
  )
