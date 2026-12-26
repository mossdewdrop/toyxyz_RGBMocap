cmake_minimum_required(VERSION 3.20)
project(mocap_engine CXX)

# Native application: browser front end + ONNX inference services, no Python.
#
# CUDA is not part of this source tree. The build links against an ONNX Runtime
# package the user already has (its CUDA build is what talks to the GPU), and at
# run time CUDA/cuDNN come from the user's own installation.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# --- Platform layer ---------------------------------------------------------
# Starting a child process, finding the executable's folder and naming the
# library path: the only things that differ between the Windows and Linux builds.
add_library(mocap_platform STATIC src/platform.cpp)
if(WIN32)
    target_link_libraries(mocap_platform PUBLIC shell32)
else()
    target_link_libraries(mocap_platform PUBLIC ${CMAKE_DL_LIBS})
endif()
# Every tool starts a stage or a service, so all of them take it.
link_libraries(mocap_platform)

# The shipped motion-correction module is SSE4.1 code built with /arch:AVX, and
# its vector headers are compiled into every user of the solver, so the whole
# build has to carry the same instruction set the numbers were validated with.
if(NOT MSVC)
    add_compile_options(-mavx)
endif()

# --- ONNX Runtime -----------------------------------------------------------
# Point ORT_DIR at an ONNX Runtime package (include/, lib/, bin/). It is taken
# from the cache first, then from the environment, so a machine with the SDK
# installed needs no extra flags.
if(NOT ORT_DIR)
    if(DEFINED ENV{ORT_DIR})
        set(ORT_DIR "$ENV{ORT_DIR}" CACHE PATH "ONNX Runtime package root" FORCE)
    elseif(DEFINED ENV{ONNXRUNTIME_DIR})
        set(ORT_DIR "$ENV{ONNXRUNTIME_DIR}" CACHE PATH "ONNX Runtime package root" FORCE)
    endif()
endif()
set(ORT_DIR "${ORT_DIR}" CACHE PATH "ONNX Runtime package root")
if(NOT EXISTS "${ORT_DIR}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "ONNX Runtime was not found: ${ORT_DIR}/include/onnxruntime_cxx_api.h is missing.\n"
        "Install the ONNX Runtime package (the CUDA build for GPU inference) and pass "
        "-DORT_DIR=<package>, or set ORT_DIR in the environment.")
endif()

if(WIN32)
    set(ORT_RUNTIME_GLOB "${ORT_DIR}/bin/onnxruntime.dll"
                         "${ORT_DIR}/bin/onnxruntime_providers_*.dll")
else()
    # The shared object's SONAME is what the linker records, so every name in the
    # package's lib folder travels with the executable and $ORIGIN finds it.
    set(ORT_RUNTIME_GLOB "${ORT_DIR}/lib/libonnxruntime.so*"
                         "${ORT_DIR}/lib/libonnxruntime_providers_*.so*")
endif()

function(add_ort_target name source)
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE "${ORT_DIR}/include")
    target_link_directories(${name} PRIVATE "${ORT_DIR}/lib")
    target_link_libraries(${name} PRIVATE onnxruntime)
    if(WIN32)
        add_custom_command(TARGET ${name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${ORT_DIR}/bin/onnxruntime.dll" "$<TARGET_FILE_DIR:${name}>/")
        # The CUDA execution provider is a separate DLL: without it beside the
        # service ONNX Runtime silently falls back to the CPU provider.
        foreach(provider onnxruntime_providers_shared onnxruntime_providers_cuda
                         onnxruntime_providers_tensorrt)
            if(EXISTS "${ORT_DIR}/bin/${provider}.dll")
                add_custom_command(TARGET ${name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            "${ORT_DIR}/bin/${provider}.dll" "$<TARGET_FILE_DIR:${name}>/")
            endif()
        endforeach()
    else()
        set_target_properties(${name} PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
        file(GLOB ORT_SHARED ${ORT_RUNTIME_GLOB})
        foreach(library ${ORT_SHARED})
            add_custom_command(TARGET ${name} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${library}"
                        "$<TARGET_FILE_DIR:${name}>/")
        endforeach()
    endif()
endfunction()

# --- Inference services -----------------------------------------------------
add_ort_target(runner src/main.cpp)
add_ort_target(detector_service src/detector_service.cpp)
add_ort_target(reid_service src/reid_service.cpp)
add_ort_target(pose_service src/pose_service.cpp)
add_ort_target(sam_service src/sam_service.cpp)
add_ort_target(flow_dit_service src/flow_dit_service.cpp)
add_ort_target(vggt_service src/vggt_service.cpp)
add_ort_target(hamer_service src/hamer_service.cpp)
add_ort_target(attn_probe tools/attn_probe.cpp)
add_ort_target(graph_determinism tools/graph_determinism.cpp)

# --- Engine-side helpers ----------------------------------------------------
add_executable(mhr_test src/mhr_test.cpp)
# GPU facts through NVML, which ships with the display driver: no CUDA toolkit.
add_executable(cuda_probe src/cuda_probe.cpp src/gpu.cpp)
add_executable(check_artifacts tools/check_artifacts.cpp src/artifacts.cpp)
add_executable(check_smpl tools/check_smpl.cpp src/artifacts.cpp src/smpl.cpp)
# The native FLAME head model: same skinning as the body, plus eyelids and the
# MediaPipe landmark sampling, driven by external coefficients.
add_executable(flame_forward tools/flame_forward.cpp src/artifacts.cpp src/smpl.cpp
               src/flame.cpp)
# The native GNM Head model: linear head model with four joints and linear blend
# skinning, driven by external coefficients (mirrors `gnm/shape/gnm_common.py`).
add_executable(gnm_forward tools/gnm_forward.cpp src/artifacts.cpp src/gnm.cpp)
# GNM's OpenXR-68 channel converters: 68 weights -> ARKit-52 and face::Params.
add_executable(gnm_openxr_probe tools/gnm_openxr_probe.cpp src/gnm_openxr.cpp
               src/face_arkit.cpp src/face_params.cpp src/artifacts.cpp)
# GNM prediction output as the project's face artifacts (face_params.npz + ARKit).
add_executable(gnm_face_export tools/gnm_face_export.cpp src/gnm_openxr.cpp
               src/face_arkit.cpp src/face_params.cpp src/artifacts.cpp)
# GNM prediction geometry: ROI framing/crop and rotation-matrix decode.
add_executable(gnm_predict_probe tools/gnm_predict_probe.cpp src/gnm_predict.cpp
               src/artifacts.cpp)
# GNM OpenXR post-processors (selective smoothing, tongue, eye wink).
add_executable(gnm_post_probe tools/gnm_post_probe.cpp src/gnm_postprocess.cpp
               src/artifacts.cpp)
# Synthetic regression probe for the GNM refinement.
add_executable(gnm_refine_probe tools/gnm_refine_probe.cpp src/gnm_refine.cpp
               src/gnm_sticky_lips.cpp src/gnm_eyeball.cpp src/gnm_convex_hull.cpp
               src/gnm.cpp src/artifacts.cpp)
# Sticky-lips anatomical term probe.
add_executable(gnm_sticky_probe tools/gnm_sticky_probe.cpp src/gnm_sticky_lips.cpp
               src/gnm.cpp src/artifacts.cpp)
# Eyeball contact / intersection anatomical term probe.
add_executable(gnm_eyeball_probe tools/gnm_eyeball_probe.cpp src/gnm_eyeball.cpp
               src/gnm.cpp src/artifacts.cpp)
# Teeth / tongue convex-hull intersection term probe.
add_executable(gnm_hull_probe tools/gnm_hull_probe.cpp src/gnm_convex_hull.cpp
               src/gnm.cpp src/artifacts.cpp)
# Synthetic regression probe for the chunked temporal fitting.
add_executable(gnm_temporal_probe tools/gnm_temporal_probe.cpp src/gnm_refine.cpp
               src/gnm_sticky_lips.cpp src/gnm_eyeball.cpp src/gnm_convex_hull.cpp
               src/gnm.cpp src/artifacts.cpp)

# --- Pipeline stages --------------------------------------------------------
# Frame decoding, shared by every stage that reads the clip: Media Foundation on
# Windows, the system libavcodec on Linux.
add_library(video_reader STATIC src/video.cpp)
if(WIN32)
    target_link_libraries(video_reader PRIVATE mfplat mfreadwrite mfuuid ole32)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(AV REQUIRED IMPORTED_TARGET libavcodec libavformat libavutil libswscale)
    target_link_libraries(video_reader PRIVATE PkgConfig::AV)
endif()
add_executable(video_probe tools/video_probe.cpp src/artifacts.cpp)
target_link_libraries(video_probe PRIVATE video_reader)
# Detector over a clip: YOLO service + the decoder.
add_executable(detect_video tools/detect_video.cpp src/artifacts.cpp src/services.cpp)
target_link_libraries(detect_video PRIVATE video_reader)
# Tracking from cached detections.
add_executable(track_boxes tools/track_boxes.cpp src/artifacts.cpp src/tracker.cpp)
# Appearance embeddings for cached detections.
add_executable(reid_crops tools/reid_crops.cpp src/artifacts.cpp src/services.cpp src/image.cpp)
# FlowHMR tokens from the SAM service.
add_executable(sam_tokens tools/sam_tokens.cpp src/artifacts.cpp src/services.cpp)
# Camera maths for the VGGT stage, without the service.
add_executable(vggt_math tools/vggt_math.cpp src/artifacts.cpp src/vggt.cpp src/image.cpp)
# Full camera stage over a decoded clip.
add_executable(vggt_camera tools/vggt_camera.cpp src/artifacts.cpp src/services.cpp
               src/vggt.cpp src/image.cpp)
# The whole FlowHMR chain for one person, streamed from the project.
add_executable(flowhmr_project tools/flowhmr_project.cpp src/artifacts.cpp src/services.cpp
               src/vggt.cpp src/image.cpp src/flow_decode.cpp src/gpu.cpp src/project.cpp
               src/vram.cpp src/camera_refine.cpp)
target_link_libraries(flowhmr_project PRIVATE video_reader)
# The people stage: detect, track, encode appearance, reconnect ids.
add_executable(people_stage tools/people_stage.cpp src/artifacts.cpp src/services.cpp
               src/tracker.cpp src/identity.cpp src/image.cpp src/project.cpp)
target_link_libraries(people_stage PRIVATE video_reader)
# Rigid shared-scene placement of one actor (mirrors `mocap/flow_placement.py`).
add_executable(place_motion tools/place_motion.cpp src/artifacts.cpp src/placement.cpp
               src/project.cpp src/smpl.cpp)
# Portable Blender project: the clip, the animation and the camera, baked into a
# `.blend` by Blender itself (the builder script installs beside this executable).
add_executable(blend_bundle tools/blend_bundle.cpp src/artifacts.cpp src/project.cpp
               src/blender.cpp src/smpl.cpp src/face_arkit.cpp src/face_params.cpp
               src/gnm.cpp src/gnm_openxr.cpp)
# Identity helpers: colour signatures and the tracker-to-person registry.
add_executable(identity_probe tools/identity_probe.cpp src/artifacts.cpp src/identity.cpp
               src/image.cpp)
# Pipeline stage 1: cached tokens + camera -> denoised parameters -> npz.
add_executable(run_flowhmr tools/run_flowhmr.cpp src/artifacts.cpp src/services.cpp
               src/flow_decode.cpp)

# --- Retarget and export ----------------------------------------------------
# Mixamo rig forward kinematics probe, retarget and BVH export.
add_executable(mixamo_probe tools/mixamo_probe.cpp src/artifacts.cpp src/mixamo.cpp
               src/anatomical_ik.cpp src/least_squares.cpp src/smpl_pose.cpp
               src/temporal_root.cpp src/pose_plan.cpp src/export_bvh.cpp src/bvh.cpp
               src/source_animation.cpp src/smoothing.cpp src/surface_roll.cpp
               src/source_surface.cpp src/correction.cpp src/banded.cpp src/hand_lock.cpp
               src/correction_settings.cpp src/foot_contacts.cpp src/contact_arm_plan.cpp src/palm_tracks.cpp
               src/foot_records.cpp src/contact_arm_solve.cpp src/palm_contacts.cpp
               src/scene_floor.cpp)
# The whole FlowHMR export chain: neutral rig, surface, fit, BVH.
add_executable(export_flow tools/export_flow.cpp src/artifacts.cpp src/smpl.cpp src/mixamo.cpp
               src/export_bvh.cpp src/bvh.cpp src/source_animation.cpp src/smoothing.cpp
               src/surface_roll.cpp src/source_surface.cpp src/correction.cpp src/banded.cpp
               src/correction_settings.cpp src/foot_contacts.cpp src/biped_bvh.cpp
               src/bvh_edit.cpp src/bvh_symmetric.cpp src/fbx_writer.cpp src/fbx_frames.cpp)
# Semantic slot inference for an imported character rig (geometry, not names).
add_executable(rig_infer tools/rig_infer.cpp src/rig_map.cpp)
# Character rig import as a stage: Blender writes the descriptor, this validates it.
add_executable(rig_import tools/rig_import_stage.cpp src/rig_map.cpp src/blender.cpp)
# Face parameters from a MediaPipe landmark set.
add_executable(face_params_probe tools/face_params_probe.cpp src/face_params.cpp
               src/artifacts.cpp)
# The One Euro filter the face parameters are smoothed with.
add_executable(one_euro_probe tools/one_euro_probe.cpp src/one_euro.cpp)
# Driver points: the face layer's second sink.
add_executable(face_points_probe tools/face_points_probe.cpp src/face_points.cpp
               src/face_bones.cpp src/face_params.cpp src/artifacts.cpp)
# The background rotation fit behind "Refine Camera Rotation".
add_executable(camera_refine_probe tools/camera_refine_probe.cpp
               src/camera_refine.cpp src/artifacts.cpp)
# The pipeline pass: decode a project's clip at a bounded width and refine its camera.
add_executable(refine_camera tools/refine_camera.cpp src/camera_refine.cpp src/artifacts.cpp)
target_link_libraries(refine_camera PRIVATE video_reader)
# The face Blender project: a submitted head with the project's expression animation.
add_executable(face_blend tools/face_blend.cpp src/blender.cpp)

# Expression bones from a parameter set.
add_executable(face_bones_probe tools/face_bones_probe.cpp src/face_bones.cpp
               src/face_params.cpp)
# The face stage: the landmarker graph over each frame's tracked box, the parameters
# from those landmarks, per-person `face_params.npz`.
add_executable(face_track tools/face_track.cpp src/face_params.cpp src/one_euro.cpp
               src/gnm_openxr.cpp src/gnm_predict.cpp src/gnm_postprocess.cpp
               src/gnm_refine.cpp src/gnm_sticky_lips.cpp src/gnm_eyeball.cpp
               src/gnm_convex_hull.cpp src/gnm.cpp
               src/face_arkit.cpp src/artifacts.cpp src/services.cpp)
# The face stage's channels as ARKit blendshape weights, for a blendshape head.
add_executable(face_arkit_export tools/face_arkit_export.cpp src/face_arkit.cpp
               src/face_params.cpp src/artifacts.cpp)
# One unified face track: the ARKit weights, the head pose values and a FLAME reference
# in a single document, so a rig, an ARKit head and the FLAME head read one source.
add_executable(face_track_export tools/face_track_export.cpp src/face_arkit.cpp
               src/face_params.cpp src/artifacts.cpp)
# The fitted ARKit-52 <-> FLAME affine map: ARKit weights to FLAME head controls and back.
add_executable(face_map_apply tools/face_map_apply.cpp src/face_arkit.cpp
               src/face_params.cpp src/artifacts.cpp)
target_link_libraries(face_track PRIVATE video_reader)
target_include_directories(face_track PRIVATE "${ORT_DIR}/include")
target_link_directories(face_track PRIVATE "${ORT_DIR}/lib")
target_link_libraries(face_track PRIVATE onnxruntime)
if(WIN32)
    add_custom_command(TARGET face_track POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ORT_DIR}/bin/onnxruntime.dll" "$<TARGET_FILE_DIR:face_track>/")
else()
    set_target_properties(face_track PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
    file(GLOB ORT_SHARED ${ORT_RUNTIME_GLOB})
    foreach(library ${ORT_SHARED})
        add_custom_command(TARGET face_track POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${library}"
                    "$<TARGET_FILE_DIR:face_track>/")
    endforeach()
endif()
# Source take onto a character rig: rotation transfer, root scaling, BVH on its own
# hierarchy, and the contact solve on the character's legs (--foot-lock).
add_executable(retarget_rig tools/retarget_rig.cpp src/rig_map.cpp src/bvh.cpp
               src/mixamo.cpp src/fbx_writer.cpp src/fbx_frames.cpp src/artifacts.cpp
               src/face_bones.cpp src/face_params.cpp src/retarget_foot.cpp
               src/correction.cpp src/correction_settings.cpp src/foot_contacts.cpp
               src/least_squares.cpp src/banded.cpp src/smoothing.cpp)
# The PMX side of the character path: a reader that refuses an unaccounted tail
# (probe), and a VMD writer for a take retargeted onto the model's own bone names.
add_executable(pmx_probe tools/pmx_probe.cpp src/pmx.cpp)
add_executable(vmd_export tools/vmd_export.cpp src/pmx.cpp src/pmx_axes.cpp src/vmd_writer.cpp
               src/sjis.cpp src/mmd_map.cpp src/mixamo.cpp src/artifacts.cpp
               src/face_params.cpp src/face_arkit.cpp)
# The neutral pose archive: axis-angle poses, root translation and the body shape.
add_executable(npz_export tools/npz_export.cpp src/smpl.cpp src/artifacts.cpp)
# The character's skinned mesh: rig.json + rig.bin into a glTF with a skin.
add_executable(character_glb tools/character_glb.cpp src/glb.cpp)
# The face-rig binding document: one bone per expression, driven by its control point.
add_executable(face_rig_export tools/face_rig_export.cpp src/face_rig.cpp src/face_bones.cpp
               src/face_params.cpp)
# VRM Animation: the humanoid bone set, animated from the take's 52 joints.
add_executable(vrma_export tools/vrma_export.cpp src/vrma.cpp src/glb.cpp src/smpl.cpp
               src/artifacts.cpp)
# The glTF container probe: header, chunks, nodes and animation accessors.
add_executable(glb_probe tools/glb_probe.cpp src/glb.cpp)
# BVH writer probe.
add_executable(bvh_probe tools/bvh_probe.cpp src/bvh.cpp)
# Character Studio naming and ZXY re-encoding for 3ds Max Biped.
add_executable(biped_probe tools/biped_probe.cpp src/biped_bvh.cpp src/mixamo.cpp)
# The optional HaMeR finger pass: crops from the saved hand boxes, the service,
# the temporal smoothing and the merge into the FlowHMR prediction.
add_executable(hand_refine tools/hand_refine.cpp src/artifacts.cpp src/hand_crop.cpp
               src/services.cpp)
target_link_libraries(hand_refine PRIVATE video_reader)
# Preview video: BGR frames to an H.264 MP4 (Media Foundation on Windows, an
# ffmpeg child on Linux).
add_executable(preview_encode tools/preview_encode.cpp src/artifacts.cpp src/mp4_writer.cpp)
if(WIN32)
    target_link_libraries(preview_encode PRIVATE mfplat mfreadwrite mfuuid ole32)
endif()
# HaMeR crop helpers: the 256x256 hand patch and the rotation smoothing.
add_executable(hand_crop_probe tools/hand_crop_probe.cpp src/artifacts.cpp src/hand_crop.cpp)
# Binary FBX writer: rest pose, bind table and the rotation/translation curves.
add_executable(fbx_probe tools/fbx_probe.cpp src/artifacts.cpp src/mixamo.cpp
               src/fbx_writer.cpp)
# Skinned surface for the browser preview.
add_executable(export_mesh tools/export_mesh.cpp src/artifacts.cpp src/smpl.cpp
               src/project.cpp)
# A character's retargeted take, baked into the same vertex stream.
add_executable(export_character_mesh tools/export_character_mesh.cpp src/project.cpp)

# --- Motion correction ------------------------------------------------------
# The Kimodo solver: upstream C++ linked as a static library. The anatomical leg
# solve is header-only; the trajectory pass is Eigen sparse ADMM.
set(KIMODO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/KimodoMotionCorrection/src/cpp")
set(EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/eigen")
if(NOT EXISTS "${KIMODO_DIR}/AnimProcessing/TrajectoryCorrector.cpp")
    message(FATAL_ERROR "The Kimodo sources are missing from ${KIMODO_DIR}")
endif()
add_library(kimodo_correction STATIC
    "${KIMODO_DIR}/Math/Matrix.cpp"
    "${KIMODO_DIR}/Math/Quaternion.cpp"
    "${KIMODO_DIR}/Math/Transform.cpp"
    "${KIMODO_DIR}/Math/Types.cpp"
    "${KIMODO_DIR}/Math/Vector.cpp"
    "${KIMODO_DIR}/AnimProcessing/InverseKinematics.cpp"
    "${KIMODO_DIR}/AnimProcessing/TrajectoryCorrector.cpp"
    "${KIMODO_DIR}/AnimProcessing/Utility.cpp")
target_include_directories(kimodo_correction SYSTEM PUBLIC "${KIMODO_DIR}" "${EIGEN_DIR}")
target_compile_definitions(kimodo_correction PUBLIC EIGEN_MPL2_ONLY)
if(MSVC)
    # The shipped runtime module was built with /arch:AVX; keep the same code
    # paths so the numbers stay comparable.
    target_compile_options(kimodo_correction PRIVATE /arch:AVX)
endif()
# Contact plan -> Kimodo solver.
add_executable(correct_motion tools/correct_motion.cpp src/artifacts.cpp
               src/motion_correction.cpp)
target_link_libraries(correct_motion PRIVATE kimodo_correction)
# Sole probes from the SMPL-X surface.
add_executable(sole_probe tools/sole_probe.cpp src/artifacts.cpp src/sole_geometry.cpp
               src/smpl_pose.cpp)
# Motion correction end to end: contact plan -> reach limits -> pose plan -> solve.
add_executable(correct_take tools/correct_take.cpp src/artifacts.cpp src/correct.cpp
               src/motion_correction.cpp src/correction.cpp src/banded.cpp
               src/anatomical_ik.cpp src/least_squares.cpp src/smpl_pose.cpp
               src/temporal_root.cpp src/pose_plan.cpp src/mixamo.cpp src/smoothing.cpp
               src/hand_lock.cpp src/correction_settings.cpp src/foot_contacts.cpp src/contact_arm_plan.cpp
               src/palm_tracks.cpp src/contact_arm_solve.cpp src/palm_contacts.cpp)
target_link_libraries(correct_take PRIVATE kimodo_correction)
# FlowHMR motion correction: prediction -> contact plan -> pose plan -> arm solve.
add_executable(correct_flow tools/correct_flow.cpp src/artifacts.cpp src/correct.cpp
               src/motion_correction.cpp src/correction.cpp src/banded.cpp
               src/anatomical_ik.cpp src/least_squares.cpp src/smpl_pose.cpp
               src/temporal_root.cpp src/pose_plan.cpp src/mixamo.cpp src/smoothing.cpp
               src/hand_lock.cpp src/correction_settings.cpp src/foot_contacts.cpp src/contact_arm_plan.cpp
               src/palm_tracks.cpp src/contact_arm_solve.cpp src/palm_contacts.cpp
               src/sole_geometry.cpp src/smpl.cpp src/project.cpp src/foot_records.cpp)
target_link_libraries(correct_flow PRIVATE kimodo_correction)

# --- Project and preview helpers -------------------------------------------
# Split a project into takes (one sub-project per visible interval).
add_executable(make_take tools/make_take.cpp src/artifacts.cpp src/project.cpp
               src/people_store.cpp)
# Project storage: receipts, atomic manifests and cache keys.
add_executable(project_probe tools/project_probe.cpp src/project.cpp src/people_store.cpp)
# Resize probe for the two resampling paths.
add_executable(image_probe tools/image_probe.cpp src/artifacts.cpp src/image.cpp)

# --- Front end --------------------------------------------------------------
# Browser front end: static site + JSON API, loopback only.
add_executable(mocap_server src/server.cpp src/scene_floor.cpp src/project.cpp
               src/foot_records.cpp src/foot_contacts.cpp src/gpu.cpp src/vram.cpp
               src/artifacts.cpp src/services.cpp src/transcode.cpp src/placement.cpp
               src/blender.cpp src/dotenv.cpp src/rig_map.cpp src/face_arkit.cpp
               src/face_params.cpp src/gnm.cpp)
target_link_libraries(mocap_server PRIVATE video_reader)
if(WIN32)
    target_link_libraries(mocap_server PRIVATE ws2_32 shell32)
endif()

# --- Install layout ---------------------------------------------------------
# <prefix>/bin      the front end and the DLLs it loads
# <prefix>/engine   the inference services and the pipeline stages
# <prefix>/models   where the exported graphs and body models live
# <prefix>/web      the static front end
set(ENGINE_TARGETS
    detector_service reid_service pose_service sam_service flow_dit_service vggt_service
    hamer_service people_stage flowhmr_project correct_flow export_flow export_mesh
    make_take hand_refine place_motion blend_bundle rig_infer rig_import retarget_rig
    export_character_mesh character_glb vmd_export npz_export vrma_export
    face_arkit_export face_rig_export face_points_probe
    face_track_export face_map_apply
    face_track cuda_probe refine_camera face_blend flame_forward)
set(DEV_TARGETS
    runner attn_probe graph_determinism mhr_test check_artifacts check_smpl
    video_probe detect_video
    track_boxes reid_crops sam_tokens vggt_math vggt_camera identity_probe run_flowhmr
    mixamo_probe bvh_probe biped_probe correct_motion sole_probe correct_take
    face_params_probe face_bones_probe face_points_probe one_euro_probe
    camera_refine_probe pmx_probe
    project_probe image_probe fbx_probe hand_crop_probe preview_encode)

install(TARGETS mocap_server RUNTIME DESTINATION bin)
install(TARGETS ${ENGINE_TARGETS} RUNTIME DESTINATION engine)
# The Blender scene builder runs inside Blender, so it travels as data.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/blend_export_scene.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/rigify_face.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/rigify_face_apply.py" DESTINATION engine)
# The character importer writes the rig descriptor the same way: inside Blender.
# tpose_normalize is the shared rest-leveling pass both Blender scripts import.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/rig_import.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/tpose_normalize.py" DESTINATION engine)
# The face deliverables are consumed inside Blender too: the ARKit weights as shape keys, the
# control points as empties, the rig as the bones those empties drive.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/face_arkit_import.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/face_points_import.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/face_rig_import.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/face_sample.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/face_blend_scene.py"
              "${CMAKE_CURRENT_SOURCE_DIR}/tools/flame_import.py"
        DESTINATION engine)
# The FLAME head model ships as a build-time conversion, not a graph: this turns a
# licensed FLAME .pkl into the .npz flame_forward reads.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/tools/flame_to_npz.py" DESTINATION engine)
# MMD characters arrive as PMX, which only MMD Tools reads; the importer enables it
# from this folder, so it travels beside the script rather than in a user profile.
# OpenCC (pure-Python) is what MMD Tools imports for name conversion.
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/character_import/mmd_tools"
                  "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/character_import/opencc"
        DESTINATION engine)
option(MOCAP_INSTALL_DEV_TOOLS "Install the development probes next to the engine" ON)
if(MOCAP_INSTALL_DEV_TOOLS)
    install(TARGETS ${DEV_TARGETS} RUNTIME DESTINATION engine)
endif()
# The ONNX Runtime library has to sit beside every executable that loads it.
if(WIN32)
    install(FILES "${ORT_DIR}/bin/onnxruntime.dll" DESTINATION bin)
    install(FILES "${ORT_DIR}/bin/onnxruntime.dll" DESTINATION engine)
    foreach(provider onnxruntime_providers_shared onnxruntime_providers_cuda
                     onnxruntime_providers_tensorrt)
        if(EXISTS "${ORT_DIR}/bin/${provider}.dll")
            install(FILES "${ORT_DIR}/bin/${provider}.dll" DESTINATION bin)
            install(FILES "${ORT_DIR}/bin/${provider}.dll" DESTINATION engine)
        endif()
    endforeach()
else()
    file(GLOB ORT_SHARED ${ORT_RUNTIME_GLOB})
    install(FILES ${ORT_SHARED} DESTINATION bin)
    install(FILES ${ORT_SHARED} DESTINATION engine)
endif()
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../web/" DESTINATION web)
# Engine data (the conversion's FlowHMR decode statistics and SAM constants) is
# installed when it has been generated; a fresh clone has not converted yet.
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../data/" DESTINATION data
        OPTIONAL)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../LICENSE"
              "${CMAKE_CURRENT_SOURCE_DIR}/../THIRD_PARTY_NOTICES.md" DESTINATION .)
# The entry point next to bin/ and models/: a launcher on Windows, a shell
# script on Linux.
if(WIN32)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../packaging/RGBMoCap.cmd" DESTINATION .)
else()
    install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/../packaging/RGBMoCap.sh" DESTINATION .)
endif()
# The deployment's settings file. An operator edits this one, so a reinstall must
# not overwrite it: it is only written when it is missing.
install(CODE "
    if(NOT EXISTS \"\${CMAKE_INSTALL_PREFIX}/.env\")
        message(STATUS \"writing the default .env\")
        file(COPY \"${CMAKE_CURRENT_SOURCE_DIR}/../packaging/.env.example\"
             DESTINATION \"\${CMAKE_INSTALL_PREFIX}\")
        file(RENAME \"\${CMAKE_INSTALL_PREFIX}/.env.example\"
             \"\${CMAKE_INSTALL_PREFIX}/.env\")
    else()
        message(STATUS \"keeping the existing .env\")
    endif()
")
# `models/` is data, not source. The graphs are far too large to copy into a
# build, so on Windows the layout links each model folder that already exists
# beside the source tree; on other hosts, or with the option off, it only makes
# the folders and leaves the note.
option(MOCAP_LINK_MODELS "Link existing model folders into the install" ON)
set(MOCAP_MODEL_DIRS graphs body_models reid yolo)
# mklink only accepts native separators; the install script converts just before
# calling it, because a native path cannot be embedded in generated CMake code.
get_filename_component(MOCAP_MODEL_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../models" ABSOLUTE)
# Decided here: the install script runs without the configure-time platform
# variables, so WIN32 is not available inside install(CODE).
set(MOCAP_LINK_ENABLED OFF)
if(WIN32 AND MOCAP_LINK_MODELS)
    set(MOCAP_LINK_ENABLED ON)
endif()
install(CODE "
    set(prefix \"\${CMAKE_INSTALL_PREFIX}\")
    file(MAKE_DIRECTORY \"\${prefix}/models\")
    file(WRITE \"\${prefix}/models/README.txt\"
         \"Put the exported ONNX graphs in models/graphs/ and the body model in\\nmodels/body_models/smplh/neutral/model.npz.\\n\")
    if(\"${MOCAP_LINK_ENABLED}\" STREQUAL \"ON\")
        foreach(name ${MOCAP_MODEL_DIRS})
            set(target \"${MOCAP_MODEL_SOURCE}/\${name}\")
            file(TO_NATIVE_PATH \"\${target}\" target)
            set(placed \"\${prefix}/models/\${name}\")
            if(EXISTS \"\${target}\" AND NOT EXISTS \"\${placed}\")
                file(TO_NATIVE_PATH \"\${placed}\" placed_native)
                execute_process(COMMAND cmd /c mklink /J \"\${placed_native}\" \"\${target}\"
                                RESULT_VARIABLE made OUTPUT_QUIET ERROR_QUIET)
                if(NOT made EQUAL 0)
                    message(STATUS \"could not link models/\${name}: place it by hand\")
                endif()
            endif()
        endforeach()
    endif()
    foreach(name ${MOCAP_MODEL_DIRS})
        if(NOT EXISTS \"\${prefix}/models/\${name}\")
            file(MAKE_DIRECTORY \"\${prefix}/models/\${name}\")
        endif()
    endforeach()
")
