# message("source dir is ${PROJECT_SOURCE_DIR}")

# project(GEOM LANGUAGES CXX)

set(LIBNAME geom)

# Certificate decisions and outward-rounded interval endpoints must retain
# IEEE finite/NaN behavior even in a caller-selected fast numerical build.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_source_files_properties(Elements/Geometry/P1Queries.cpp TreeOverset/ForegroundSnapshot.cpp TreeOverset/PartitionPolicy.cpp Cartesian/DistributedSizeField.cpp Interface/DistributedDonorPointRoute.cpp PROPERTIES
        COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()

set(LINKS dnds)

set(LINKS_SHARED
dnds_shared
${DNDS_EXTERNAL_LIBS}
)

message(STATUS "DNDS_PCH_TARGETS: ${DNDS_PCH_TARGETS}")

set(CPPS
Elements/Elements.cpp
Elements/Geometry/P1Queries.cpp
TreeOverset/ForegroundSnapshot.cpp
TreeOverset/PartitionPolicy.cpp
TreeOverset/NativeMigration.cpp
Cartesian/DistributedSizeField.cpp
Periodic/PeriodicInfo.cpp
Interface/BoundaryInterface.cpp
Interface/DistributedDonorPointRoute.cpp
Spatial/ElementGeometry.cpp
Spatial/BoundingBoxTree.cpp
Spatial/SurfacePointMap.cpp
Connectivity/MeshConnectivity.cpp
Access/RelationAccess_Operations.cpp
Connectivity/AdjacencyRegistry_Operations.cpp
Connectivity/AdjacencyRegistry.cpp
Connectivity/MeshConnectivity_Ghost.cpp
Unstructured/UnstructuredMesh.cpp
Access/MeshAccess.cpp
Access/CellFaceIncidence.cpp
Access/UnstructuredMesh_Access.cpp
Geometry/UnstructuredMesh_Geometry.cpp
Geometry/MeshEdit.cpp
Unstructured/UnstructuredMeshSnapshot.cpp
Unstructured/UnstructuredMeshState.cpp
Unstructured/NativeMeshBuilder.cpp
Transition/NativeMeshTransition.cpp
Unstructured/NativeMeshPreparation.cpp
Unstructured/NativeMeshBuilder_Construct.cpp
Connectivity/NativeMeshTopology_Prepare.cpp
Unstructured/UnstructuredMesh_Topology.cpp
Transition/NativeMeshPartitionGraph_Owned.cpp
Transition/NativeMeshAssembler.cpp
IO/NativeMeshArchive.cpp
Compat/NativeMeshLegacyArchive.cpp
IO/NativeMeshCGNS.cpp
IO/NativeMeshOpenFOAM.cpp
IO/NativeMeshPeriodicImport.cpp
Connectivity/NativeMeshTopology.cpp
Connectivity/NativeMeshClosure.cpp
Refinement/NativeMeshRefinement.cpp
Refinement/NativeMeshRefinement_Elevation.cpp
Refinement/NativeMeshExtraction.cpp
Geometry/NativeMeshSmoothing.cpp
IO/NativeMeshOutput.cpp
IO/NativeMeshSerialOutput.cpp
Transition/MeshTransition.cpp
Access/EntitySpace.cpp
IO/UnstructuredMesh_Output.cpp
Compat/UnstructuredMesh_SerialPartition.cpp
Refinement/UnstructuredMesh_Elevation.cpp
Refinement/UnstructuredMesh_ElevationSmooth.cpp
Refinement/UnstructuredMesh_ElevationElasticity.cpp
Geometry/UnstructuredMesh_WallDistance.cpp
Transition/ReorderPlan.cpp
Transition/SerialAdjReordering.cpp
)

if (DNDS_USE_CUDA)
list(APPEND CPPS Periodic/PeriodicInfo.cu)
endif()

dnds_add_lib_pair(${LIBNAME} "${CPPS}" "${LINKS}" "${LINKS_SHARED}" "${DNDS_PCH_TARGETS}"
    ON ON)  # FAST, EXCLUDE
# Public headers and inline accessors expose the underlying native module.
target_link_libraries(${LIBNAME}_shared INTERFACE dnds_shared)

# install(TARGETS ${LIBNAME}
#     LIBRARY DESTINATION "DNDSR/lib"
#     ARCHIVE DESTINATION "DNDSR/lib"
#     COMPONENT libs
# )

install(TARGETS ${LIBNAME}_shared
    LIBRARY DESTINATION "DNDSR/lib"
    ARCHIVE DESTINATION "DNDSR/lib"
    COMPONENT py OPTIONAL
)

# Also install into the python package tree for editable installs
install(TARGETS ${LIBNAME}_shared
    LIBRARY DESTINATION "${PROJECT_SOURCE_DIR}/python/DNDSR/_lib"
    COMPONENT py OPTIONAL
)

set(CPPS_BIND
Interface/BoundaryInterface_bind.cpp
Bindings/geom_pybind11.cpp
Elements/Elements_bind.cpp
Unstructured/UnstructuredMesh_bind.cpp
)

list(APPEND CPPS_BIND
    Compat/AdjPairTracked_bind_inst/AdjPairTracked_bind_1_1_N.cpp
    Compat/AdjPairTracked_bind_inst/AdjPairTracked_bind_2_2_N.cpp
    Compat/AdjPairTracked_bind_inst/AdjPairTracked_bind_I_I_N.cpp)

dnds_add_py_module(${LIBNAME}_pybind11 "${CPPS_BIND}" "${LIBNAME}_shared;${LINKS_SHARED}" "${DNDS_PCH_TARGETS_FAST}"
    ON ON ON)  # SHARED,FAST, EXCLUDE

install(
  TARGETS ${LIBNAME}_pybind11
  DESTINATION "DNDSR/Geom/_ext"
  COMPONENT py OPTIONAL
)
install(
  TARGETS ${LIBNAME}_pybind11
  DESTINATION "${PROJECT_SOURCE_DIR}/python/DNDSR/Geom/_ext"
  COMPONENT py OPTIONAL
)

