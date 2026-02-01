/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file resize_nearest_neighbor_v2.cc
 * \brief resize_nearest_neighbor_v2
 */
#include "resize_nearest_neighbor_v2_tiling_base.h"

namespace optiling {
static constexpr int64_t MAX_UINT16 = 65535;
static constexpr int64_t NUM_FP32_ONE_BLCOK = 8;
static constexpr int64_t NUM_FP16_ONE_BLCOK = 16;

static void GetTiling4Default(const ResizeClassCompileParamsRT* compileParams, const bool isWNw,
                              ResizeClassTilingParamsRT* tilingParams) {
  auto hMax = (tilingParams->output_height + compileParams->core_num - 1) / compileParams->core_num;
  hMax = (tilingParams->output_height + hMax - 1) / hMax;
  auto imageBatchC1 = tilingParams->input_batch * tilingParams->input_c1;
  auto cutWidthTotal = isWNw ? tilingParams->input_width : tilingParams->output_width;
  auto w_max = (cutWidthTotal + compileParams->core_num - 1) / compileParams->core_num;
  w_max = (cutWidthTotal + w_max - 1) / w_max;
  for (int64_t i = 0; i < compileParams->core_num; ++i) {
    int64_t cutWidthNumTmp = pow(VALUE_TWO, i);
    if (cutWidthNumTmp > compileParams->core_num) {
      tilingParams->cut_width_num = min(cutWidthNumTmp / VALUE_TWO, w_max);
      break;
    }
    OP_TILING_CHECK(cutWidthNumTmp == 0,
      VECTOR_INNER_ERR_REPORT_TILIING("cutWidthNumTmp", "cutWidthNumTmp = 0 is not support"),
      return );  
    int64_t wSigment = (cutWidthTotal + cutWidthNumTmp - 1) / cutWidthNumTmp;
    if (wSigment <= SIGMENT_256) {
      tilingParams->cut_width_num = min(cutWidthNumTmp, w_max);
      break;
    }
  }
  auto leftCoreNum = compileParams->core_num / tilingParams->cut_width_num;
  auto nc_max = (imageBatchC1 + leftCoreNum - 1) / leftCoreNum;
  nc_max = (imageBatchC1 + nc_max - 1) / nc_max;
  // when w_cut * NC1 > compileParams->max_w_sigment, will cut NC1 first
  int64_t wSigment = (cutWidthTotal + tilingParams->cut_width_num - 1) / tilingParams->cut_width_num;
  auto image_batch_c1_w = imageBatchC1 * min(wSigment, int64_t(SIGMENT_128));
  auto ncCutByCompile = (image_batch_c1_w + compileParams->max_w_len - 1) / compileParams->max_w_len;
  if (image_batch_c1_w > compileParams->max_w_len) {
    tilingParams->cut_batch_c1_num = min(ncCutByCompile, nc_max);
    tilingParams->cut_batch_c1_num = max(int64_t(1), tilingParams->cut_batch_c1_num);
    leftCoreNum = compileParams->core_num / (tilingParams->cut_width_num * tilingParams->cut_batch_c1_num);
  }
  // cut h
  tilingParams->cut_height_num = min(leftCoreNum, hMax);
  tilingParams->cut_height_num = tilingParams->cut_height_num != 0 ? tilingParams->cut_height_num : 1;
}

static bool IsSmallImageTilingBranch(const ResizeClassTilingParamsRT* tiling_params, int64_t c0_blocks) {
  static constexpr int64_t threshold_100 = 100;
  static constexpr int64_t threshold_128 = 128;
  return tiling_params->cut_height_num * tiling_params->cut_width_num == 1 &&
         tiling_params->input_height * tiling_params->input_width < threshold_100 &&
         tiling_params->output_height * tiling_params->output_width * c0_blocks <= MAX_UINT16 &&
         tiling_params->output_width <= threshold_128;
}

static bool isSpecificScaleFactor(const ResizeClassCompileParamsRT* compile_params, int64_t in, int64_t out){
  if (!IsIntegerResize(compile_params, in, out) || in == 1) {
    return false;
  }
  int64_t scale = out / in;
  std::vector<int64_t> specific_scale_factor = {41, 47, 55, 61, 82, 83, 94, 97, 107, 109, 110, 115,
                                             121, 122, 123, 141, 159, 164, 165, 166, 188, 189, 194};
  if (std::find(specific_scale_factor.begin(), specific_scale_factor.end(), scale) != specific_scale_factor.end()) {
    return true;
  }
  return false;
}

bool DoResizeNearestNeighborV2Tiling(const ResizeClassCompileParamsRT* compile_params,
                                     const ResizeClassRunParams& run_info, ResizeClassTilingParamsRT* tiling_params) {
  int64_t dataEachBlock = NUM_FP32_ONE_BLCOK;  // float32
  if (run_info.input_dtype == ge::DT_FLOAT16 || run_info.input_dtype == ge::DT_BF16) {
    dataEachBlock = NUM_FP16_ONE_BLCOK;
  }
  auto c0_blocks = run_info.input_c0 / dataEachBlock;

  // check whether h,w to nh,nw
  bool isHNh = IsIntegerResize(compile_params, tiling_params->input_height, tiling_params->output_height);
  bool isWNw = IsIntegerResize(compile_params, tiling_params->input_width, tiling_params->output_width);

  // h is not h -> mh and w -> nw, will run output cut branch
  // is the n is too large (> 100), will not use high performance branch
  static constexpr int64_t threshold_100 = 100;
  isWNw = (!isHNh && (tiling_params->output_width / tiling_params->input_width) > threshold_100) ? false : isWNw;

  // will use DEFAULT branch
  if (isWNw && isHNh) {
    auto hScale = tiling_params->output_height / tiling_params->input_height;
    auto wScale = tiling_params->output_width / tiling_params->input_width;
    // 1. if wScale is larger than ub_max // C0, w_in_per_loop will less than 1
    // 2. data_move dst_gap stride should be less than 65536
    if (wScale > compile_params->max_w_len ||
        hScale * tiling_params->input_width * wScale * c0_blocks > MAX_UINT16) {
      isWNw = false;
    }
  }

  auto smallImageFlag = 0;
  auto hTilingAlignFlag = RESIZE_ALIGN_MODE_DEFAULT;
  auto wTilingAlignFlag = isWNw ? RESIZE_ALIGN_MODE_ALIGN_ENLARGE : RESIZE_ALIGN_MODE_DEFAULT;
  if (isWNw && tiling_params->output_width == tiling_params->input_width) {
    wTilingAlignFlag = RESIZE_ALIGN_MODE_EQUAL;
  }

  if (isHNh && isWNw) {
    // process h * w, so cut by nc1 first from input
    hTilingAlignFlag = RESIZE_ALIGN_MODE_ALIGN_ENLARGE;
    GetTiling4HW2MHNW(compile_params, tiling_params);
    if (IsSmallImageTilingBranch(tiling_params, c0_blocks)) {
      smallImageFlag = 1;
    }
  } else {
    // process nc1 * w
    // 1. first cut by w to get more nc1
    // 2. second cut h
    GetTiling4Default(compile_params, isWNw, tiling_params);
  }

  /* Tiling key expression: 1abcde
      a: whether H is integer zoom-in.
      b: whether W is integer zoom-in. 3: srcW = dstW
      c/d: not used currently
      e: particular flag for SMALL images AlignHW

  Note: Attribute align_corners or half_pixel_centers with True value will be considered as 100000
  */
  tiling_params->tiling_key = tiling_params->tiling_key + hTilingAlignFlag * HEIGHT_ALIGN_FLAG +
      wTilingAlignFlag * width_ALIGN_FLAG + smallImageFlag * SMALL_IMAGE_FLAG;
  tiling_params->core_num = compile_params->core_num;
  bool is_h_specific = isSpecificScaleFactor(compile_params, tiling_params->input_height, tiling_params->output_height);
  bool is_w_specific = isSpecificScaleFactor(compile_params, tiling_params->input_width, tiling_params->output_width);
  if (is_h_specific || is_w_specific) {
    tiling_params->tiling_key = DEFAULT_TILING_MODE;
  }
  return true;
}

ge::graphStatus Tiling4ResizeNearestNeighborV2(gert::TilingContext* context) {
  // get compile info ptr
  const ResizeNearestNeighborV2CompileInfo* compileInfo =
      static_cast<const ResizeNearestNeighborV2CompileInfo*>(context->GetCompileInfo());
  OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

  return Tiling4ResizeNearestNeighborV2ForAscendC(context, compileInfo);

}
static ge::graphStatus TilingPrepareTiling(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<UpsampleNearest3dCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();

    OP_CHECK_IF(
        compileInfo->coreNum <= 0, OP_LOGE(context->GetNodeName(), "ResizeNearestNeighborV2CompileInfo GetHardwareInfo Failed"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
// register tiling interface of the ResizeNearestNeighborV2 op.
IMPL_OP_OPTILING(ResizeNearestNeighborV2)
    .Tiling(Tiling4ResizeNearestNeighborV2)
    .TilingParse<ResizeNearestNeighborV2CompileInfo>(TilingPrepareTiling);
}  // namespace optiling
