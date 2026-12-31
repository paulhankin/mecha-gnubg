/*
 * Copyright (C) 1999-2002 Gary Wong <gtw@gnu.org>
 * Copyright (C) 2002-2017 the AUTHORS
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *
 * $Id: neuralnet.h,v 1.36 2020/06/05 20:08:31 plm Exp $
 */

#ifndef NEURALNET_H
#define NEURALNET_H

#include <stdio.h>
#include "common.h"

/* The activity of the hidden nodes is 1 / (1 + e^(-rBetaHidden * sum)), or
 * max(sum, 0)^2 if rBetaHidden is this. That is faster to calculate. gnubg
 * versions that don't know it refuse to load such a net. */
#define NN_SQUARED_RELU (-1.0f)

typedef struct {
    unsigned int cInput;
    unsigned int cHidden;
    unsigned int cOutput;
    int nTrained;
    float rBetaHidden;
    float rBetaOutput;
    float *arHiddenWeight;
    float *arOutputWeight;
    float *arHiddenThreshold;
    float *arOutputThreshold;
} neuralnet;

typedef enum {
    NNEVAL_NONE,
    NNEVAL_SAVE,
    NNEVAL_FROMBASE
} NNEvalType;

typedef enum {
    NNSTATE_NONE = -1,
    NNSTATE_INCREMENTAL,
    NNSTATE_DONE
} NNStateType;

typedef struct {
    NNStateType state;
    float *savedBase;
    float *savedIBase;
#if !defined(USE_SIMD_INSTRUCTIONS)
    unsigned int cSavedIBase;
#endif
} NNState;

extern void NeuralNetDestroy(neuralnet * pnn);
#if !defined(USE_SIMD_INSTRUCTIONS)
extern int NeuralNetEvaluate(const neuralnet * pnn, float arInput[], float arOutput[], NNState * pnState);
#else
extern int NeuralNetEvaluateSSE(const neuralnet * pnn, float arInput[], float arOutput[], NNState * pnState);
extern int NeuralNetEvaluateBoardSSE(const neuralnet * pnn, const unsigned int anBoard[2][25],
                                     const unsigned int aOccupied[2], float arOutput[]);
/* The sums of the hidden nodes for each number of chequers on each point */
#if defined(USE_AVX512)
#include <immintrin.h>
#include <stdint.h>
#define NN_POINTS 64            /* 32 for each side: some of them are always empty */
extern __m512 NeuralNetPointSums512(const float arPointSums[], const float arFrom[], const unsigned char auchOld[64],
                                    const unsigned char auchNew[64], uint64_t m);
extern void NeuralNetPad512(neuralnet * pnn);
extern void NeuralNetEvaluateSums512(const neuralnet * pnn, __m512 aSum[16], const unsigned int c, __m512 aOutput[5]);
#else
#define NN_POINTS 57            /* 25 for each side, and up to a last one that is always empty */
#endif
extern float *NeuralNetPointSums(const neuralnet * pnn);
extern void NeuralNetEvaluatePoints(const neuralnet * pnn, const float arPointSums[], const float arFrom[],
                                    const unsigned int anKey0[7], const unsigned int anKey1[7], float arOutput[]);
extern void NeuralNetEvaluateFrom(const neuralnet * pnn, const float arFrom[], const unsigned int aiInput[],
                                  const float arDiff[], const unsigned int cActive, float arSave[], float arOutput[]);
extern unsigned int NeuralNetDiffInputs(const float arInput[], const float arBase[], const unsigned int cInput,
                                        const unsigned int iFirst, unsigned int aiInput[], float arDiff[]);
#endif
extern int NeuralNetLoad(neuralnet * pnn, FILE * pf);
extern int NeuralNetLoadBinary(neuralnet * pnn, FILE * pf);
extern int NeuralNetSaveBinary(const neuralnet * pnn, FILE * pf);
extern int SIMD_Supported(void);

/* Try to determine whether we are 64-bit or 32-bit */
#if defined(_WIN32) || defined(_WIN64)
#if defined(_WIN64)
#define ENVIRONMENT64
#else
#define ENVIRONMENT32
#endif
#endif

#if defined(__GNUC__)
#if defined(__x86_64__)
#define ENVIRONMENT64
#else
#define ENVIRONMENT32
#endif
#endif

#endif
