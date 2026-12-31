#ifndef FACESHIFT_H
#define FACESHIFT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FaceShiftHandle FaceShiftHandle;

typedef struct FfiEngineCapabilities {
    bool has_occluder;
    bool has_enhancer;
    uint32_t swapper_crop_size;
} FfiEngineCapabilities;

typedef struct FfiSwapConfig {
    float det_threshold;
    float blend_strength;
    float color_correction;
    float mask_feather;
    bool enable_enhancer;
    float enhancer_blend;
    bool enable_occluder;
    bool enable_smoothing;
    float split_ratio;
    uint32_t max_faces;
} FfiSwapConfig;

typedef struct FfiFaceMapping {
    const float *source_embedding;
    const float *target_embedding;
    float similarity_threshold;
} FfiFaceMapping;

typedef struct FfiFrameTelemetry {
    uint32_t faces_detected;
    uint32_t faces_swapped;
    float detect_ms;
    float swap_ms;
    float enhance_ms;
    float blend_ms;
    float total_ms;
} FfiFrameTelemetry;

typedef struct FfiScannedFace {
    float embedding[512];
    float score;
    float x1;
    float y1;
    float x2;
    float y2;
    double timestamp_sec;
    uint8_t *thumbnail_rgb;
    size_t thumbnail_len;
    uint32_t thumbnail_size;
} FfiScannedFace;

typedef struct FfiScannedFaceList {
    FfiScannedFace *items;
    size_t len;
} FfiScannedFaceList;

typedef struct FfiPersonCluster {
    uint32_t cluster_id;
    uint32_t appearances;
    float best_score;
    double first_timestamp_sec;
    float embedding[512];
    uint8_t *thumbnail_rgb;
    size_t thumbnail_len;
    uint32_t thumbnail_size;
} FfiPersonCluster;

typedef struct FfiPersonClusterList {
    FfiPersonCluster *items;
    size_t len;
} FfiPersonClusterList;

const char *faceshift_engine_version(void);
const char *faceshift_last_error(void);

FaceShiftHandle *faceshift_create_engine(
    const char *detector_path,
    const char *recognizer_path,
    const char *swapper_path,
    const char *occluder_path,
    const char *enhancer_path,
    uint32_t provider,
    const char *cache_dir
);

void faceshift_destroy_engine(FaceShiftHandle *handle);

bool faceshift_engine_capabilities(
    const FaceShiftHandle *handle,
    FfiEngineCapabilities *out_caps
);

void faceshift_reset_tracking(FaceShiftHandle *handle);

bool faceshift_extract_source_face_from_file(
    FaceShiftHandle *handle,
    const char *image_path,
    float *out_embedding_512,
    uint8_t *out_thumb_rgb_128,
    float *out_score
);

bool faceshift_extract_source_face_from_frame(
    FaceShiftHandle *handle,
    const uint8_t *data,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint32_t pixel_format,
    float *out_embedding_512,
    uint8_t *out_thumb_rgb_128,
    float *out_score
);

bool faceshift_swap_frame(
    FaceShiftHandle *handle,
    uint8_t *data,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint32_t pixel_format,
    FfiSwapConfig config,
    const FfiFaceMapping *mappings,
    size_t mappings_len,
    float dt_sec,
    FfiFrameTelemetry *out_telemetry
);

FfiScannedFaceList faceshift_scan_frame(
    FaceShiftHandle *handle,
    const uint8_t *data,
    uint32_t width,
    uint32_t height,
    uint32_t stride,
    uint32_t pixel_format,
    double timestamp_sec,
    float det_threshold
);

void faceshift_free_scanned_faces(FfiScannedFaceList list);

FfiPersonClusterList faceshift_cluster_faces(
    const FfiScannedFace *samples,
    size_t len,
    float similarity_threshold
);

void faceshift_free_person_clusters(FfiPersonClusterList list);

#ifdef __cplusplus
}
#endif

#endif /* FACESHIFT_H */
