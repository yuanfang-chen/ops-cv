/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aipp_struct.h
 * \brief aipp struct
 */

#ifndef AIPP_OP_KERNEL_ARCH35_STRUCT_H
#define AIPP_OP_KERNEL_ARCH35_STRUCT_H

struct AippTilingData {
    struct CscParam {
        int16_t cscSwitch;

        int16_t cscMatrix00;
        int16_t cscMatrix01;
        int16_t cscMatrix02;
        int16_t cscMatrix10;
        int16_t cscMatrix11;
        int16_t cscMatrix12;
        int16_t cscMatrix20;
        int16_t cscMatrix21;
        int16_t cscMatrix22;
        int16_t outBias0;  
        int16_t outBias1;
        int16_t outBias2;
        int16_t inBias0;
        int16_t inBias1;
        int16_t inBias2;
    };

    struct CropParam {
        int16_t cropSwitch;

        uint32_t cropStartPosH;
        uint32_t cropStartPosW;
        uint32_t cropSizeH;
        uint32_t cropSizeW;
    };

    struct DtcParam {
        int16_t dtcPixelMeanChn0;
        int16_t dtcPixelMeanChn1;
        int16_t dtcPixelMeanChn2;
        int16_t dtcPixelMeanChn3;
        float dtcPixelMinChn0;
        float dtcPixelMinChn1;
        float dtcPixelMinChn2;
        float dtcPixelMinChn3;
        float dtcPixelVarReciChn0;
        float dtcPixelVarReciChn1;
        float dtcPixelVarReciChn2;
        float dtcPixelVarReciChn3;
    };

    uint8_t imageFormat = 0;
    uint8_t outputFormat = 0;

    uint32_t batchNum = 1;
    uint32_t channelNum = 3;
    uint32_t inputSizeW = 0;
    uint32_t inputSizeH = 0;

    CscParam cscParam = {0};
    CropParam cropParam = {0};
    DtcParam dtcParam = {0};
};

#endif // AIPP_OP_KERNEL_ARCH35_STRUCT_H