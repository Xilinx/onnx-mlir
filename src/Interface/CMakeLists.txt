# SPDX-License-Identifier: Apache-2.0
# Modifications (c) Copyright 2026 Advanced Micro Devices, Inc. or its
# affiliates

add_onnx_mlir_interface(ShapeInferenceOpInterface)
add_onnx_mlir_interface(ShapeHelperOpInterface)
add_onnx_mlir_interface(DeferredConstantOpInterface)
add_onnx_mlir_interface(InferBackwardIntRangeInterface)
add_onnx_mlir_interface(DequantizationOpInterface)
add_onnx_mlir_interface(StructuralOperandOpInterface)
add_onnx_mlir_interface(ResultTypeInferenceOpInterface)
add_onnx_mlir_interface(HasOnnxSubgraphOpInterface)
add_onnx_mlir_interface(SpecializedKernelOpInterface)
add_onnx_mlir_interface(TensorNameInference)

add_onnx_mlir_library(OMShapeInferenceOpInterface
  ShapeInferenceOpInterface.cpp

  DEPENDS
  OMONNXIncGen
  OMShapeInferenceOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  LLVMSupport
  )

add_onnx_mlir_library(OMShapeHelperOpInterface
  ShapeHelperOpInterface.cpp

  DEPENDS  
  OMMlirDialects
  OMShapeHelperOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  )

add_onnx_mlir_library(OMDeferredConstantOpInterface
  DeferredConstantOpInterface.cpp

  DEPENDS
  OMDeferredConstantOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )

add_onnx_mlir_library(OMInferBackwardIntRangeInterface
  InferBackwardIntRangeInterface.cpp

  DEPENDS
  OMInferBackwardIntRangeInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRInferIntRangeInterface
  LLVMSupport
  )

add_onnx_mlir_library(OMDequantizationOpInterface
  DequantizationOpInterface.cpp

  DEPENDS
  OMDequantizationOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )

add_onnx_mlir_library(OMStructuralOperandOpInterface
  StructuralOperandOpInterface.cpp

  DEPENDS
  OMStructuralOperandOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  )

add_onnx_mlir_library(OMResultTypeInferenceOpInterface
  ResultTypeInferenceOpInterface.cpp

  DEPENDS  
  OMResultTypeInferenceOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  LLVMSupport
  )

add_onnx_mlir_library(OMHasOnnxSubgraphOpInterface
  HasOnnxSubgraphOpInterface.cpp

  DEPENDS  
  OMHasOnnxSubgraphOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  LLVMSupport
  )

add_onnx_mlir_library(OMSpecializedKernelOpInterface
  SpecializedKernelOpInterface.cpp

  DEPENDS  
  OMSpecializedKernelOpInterfaceIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  LLVMSupport
  )

add_onnx_mlir_library(OMTensorNameInference
	TensorNameInference.cpp

	DEPENDS
	OMTensorNameInferenceIncGen

	LINK_LIBS PUBLIC
	MLIRIR
	LLVMSupport
)
