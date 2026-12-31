// *****************************************************************************
//    file: gpu/shared/texel.h
// purpose: How a picture's values are kept: the bytes of one channel value. The
//          processor's pictures (image_texture.h) say it for each of their sizes,
//          and the card keeps and reads them so (texture.h texelOf).
// *****************************************************************************

#ifndef MRT_GPU_TEXEL_H
#define MRT_GPU_TEXEL_H

enum TexelForm {
	TEXEL_BYTE  = 1,		// v / 255
	TEXEL_WORD  = 2,		// v / 65535
	TEXEL_FLOAT = 4			// v as it is (slopes, a legacy PPM)
};

#endif
