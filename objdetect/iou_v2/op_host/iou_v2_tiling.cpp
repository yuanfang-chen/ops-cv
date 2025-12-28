/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "iou_v2_tiling.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

namespace optiling {

// 常量定义
static constexpr uint32_t FLOAT_DTYPE_KEY = 0;
static constexpr uint32_t FLOAT16_DTYPE_KEY = 1;
static constexpr uint32_t BFLOAT16_DTYPE_KEY = 2;
static constexpr uint32_t ALIGNED_KEY = 4;
static constexpr uint32_t UNALIGNED_KEY = 7;
static constexpr uint32_t MODE_IOF_KEY = 10;
static constexpr uint32_t MIN_SIZE_PER_CORE = 4096;
static constexpr uint32_t FLOAT_SIZE = 4;
static constexpr uint32_t HALF_SIZE = 2;
static constexpr uint32_t BLOCK_SIZE = 32;
static constexpr uint32_t ATTR_STR = 0;
static constexpr uint32_t ATTR_FLOAT = 1;
static constexpr uint32_t ATTR_BOOL = 2;

// 辅助函数
template <typename T1, typename T2>
inline T1 CeilDiv(T1 a, T2 b) {
    T1 bTemp(b);
    return bTemp == 0 ? a : (a + bTemp - 1) / bTemp;
}

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b) {
    return CeilDiv(a, b) * b;
}

template <typename T>
inline T ClampSub(T a, T b) {
    return a <= b ? 0 : (a - b);
}

bool IsOutOfBound(uint64_t maxLen, uint64_t bBoxLen, uint64_t ubSize, bool isFloat) {
    if (bBoxLen > maxLen) {
        bBoxLen = maxLen;
    }
    uint64_t factor = isFloat ? 36 : 38;
    return factor * maxLen * bBoxLen + BLOCK_SIZE * (maxLen + bBoxLen) > ubSize;
}

uint32_t GetTilingKey(const gert::TilingContext *context, uint64_t &dataSize) {
    uint32_t tilingKey = 0;
    auto dyDataType = context->GetInputDesc(0)->GetDataType();
    switch (dyDataType) {
        case ge::DT_FLOAT:
            tilingKey += FLOAT_DTYPE_KEY;
            dataSize = FLOAT_SIZE;
            break;
        case ge::DT_FLOAT16:
            tilingKey += FLOAT16_DTYPE_KEY;
            dataSize = HALF_SIZE;
            break;
        case ge::DT_BF16:
            tilingKey += BFLOAT16_DTYPE_KEY;
            dataSize = HALF_SIZE;
            break;
        default:
            OP_LOGE("Unsupported data type.");
            return 0;
    }

    const char *mode = context->GetAttrs()->GetStr(0);
    if (mode && strcmp(mode, "iof") == 0) {
        tilingKey += MODE_IOF_KEY;
    }

    bool aligned = *context->GetAttrs()->GetBool(2);
    tilingKey += aligned ? ALIGNED_KEY : UNALIGNED_KEY;

    return tilingKey;
}

ge::graphStatus Tiling4IouV2(gert::TilingContext *context) {
    if (context->GetAttrs()->GetStr(ATTR_STR) == nullptr ||
        context->GetAttrs()->GetFloat(ATTR_FLOAT) == nullptr ||
        context->GetAttrs()->GetBool(ATTR_BOOL) == nullptr) {
        OP_LOGD("Tiling4IouV2: attrs have nullptr.");
        return ge::GRAPH_FAILED;
    }

    uint64_t dataSize = 0;
    context->SetTilingKey(GetTilingKey(context, dataSize));

    IouV2TilingData tiling;
    float eps = *context->GetAttrs()->GetFloat(1);
    tiling.set_eps(eps);

    uint64_t bBoxLength = context->GetInputShape(0)->GetStorageShape().GetShapeSize() / 4;
    uint64_t gtBoxLength = context->GetInputShape(1)->GetStorageShape().GetShapeSize() / 4;
    tiling.set_bBoxLength(bBoxLength);
    tiling.set_gtBoxLength(gtBoxLength);

    uint64_t alignBase = BLOCK_SIZE / dataSize;
    bBoxLength = CeilAlign(bBoxLength, alignBase);
    gtBoxLength = CeilAlign(gtBoxLength, alignBase);

    uint64_t ubSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint64_t maxCoreNum = ascendcPlatform.GetCoreNumAiv();

    uint64_t totalDataSize;
    uint64_t tempLoop;
    uint64_t maxLength;
    bool aligned = *context->GetAttrs()->GetBool(2);

    if (!aligned) {
        uint64_t validSubLen = std::min(bBoxLength, gtBoxLength);
        totalDataSize = (gtBoxLength * validSubLen * 9 + (gtBoxLength + validSubLen) * 8) * FLOAT_SIZE;
        totalDataSize += (dataSize == FLOAT_SIZE ? 0 : gtBoxLength * validSubLen * 2);
        tempLoop = CeilDiv(totalDataSize, MIN_SIZE_PER_CORE);
        maxLength = 64;
        while (IsOutOfBound(maxLength, bBoxLength, ubSize, dataSize == FLOAT_SIZE) && maxLength > alignBase) {
            maxLength -= alignBase;
        }
    } else {
        uint64_t rowNum = dataSize == FLOAT_SIZE ? 17 : 21;
        totalDataSize = gtBoxLength * rowNum * FLOAT_SIZE;
        tempLoop = std::min(CeilDiv(totalDataSize, MIN_SIZE_PER_CORE), CeilDiv(gtBoxLength, alignBase));
        maxLength = ubSize / (rowNum * FLOAT_SIZE) / alignBase * alignBase;
    }

    uint64_t coreNum = 1;
    uint64_t loopNum = 1;
    uint64_t tileLength = 0;
    uint64_t frontCoreNum = 0;

    if (totalDataSize <= MIN_SIZE_PER_CORE) {
        tileLength = CeilAlign(gtBoxLength, alignBase);
    } else if (tempLoop <= maxCoreNum) {
        tileLength = CeilAlign(CeilDiv(gtBoxLength, tempLoop), alignBase);
        coreNum = CeilDiv(gtBoxLength, tileLength);
    } else if (gtBoxLength <= maxLength * maxCoreNum) {
        tileLength = CeilAlign(CeilDiv(gtBoxLength, maxCoreNum), alignBase);
        coreNum = CeilDiv(gtBoxLength, tileLength);
    } else {
        coreNum = maxCoreNum;
        uint64_t totalLoop = CeilDiv(gtBoxLength, maxLength);
        loopNum = totalLoop / maxCoreNum;
        frontCoreNum = totalLoop % maxCoreNum;
        tileLength = CeilAlign(CeilDiv(gtBoxLength, totalLoop), alignBase);
    }

    context->SetBlockDim(coreNum);
    tiling.set_loopNum(loopNum);
    tiling.set_tileLength(tileLength);
    tiling.set_frontCoreNum(frontCoreNum);
    tiling.set_subTileLen(std::min(tileLength, bBoxLength));

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse4IouV2([[maybe_unused]] gert::TilingParseContext *context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(IouV2)
    .Tiling(Tiling4IouV2)
    .TilingParse<IouV2CompileInfo>(TilingParse4IouV2);

} // namespace optiling
