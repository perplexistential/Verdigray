// filename: functions.cc
// created: Feb 22, 2007
// description:
// 	the definitions of the utilitary functions

#include "functions.h"
#include "sampler.h"

thread_local PixelSampler pixSamp;

gmVector3 castRay(ray_t& thisRay, double t0, double t1,
		double time, int recDepth){

	// the color to be returnedf
	gmVector3 finalColor;
	hit_t hit;

	/* loop over the object list of the scene */
	/* to check for an intersection			  */
	surface_t* hitSurface = scene.checkIntersections(thisRay, t0, t1, hit, time);
	//material* hitSurfaceMat = hitSurface.getMaterial();

	// a traced light in front (scene.h, mrt-86): camera, mirror and glass rays see
	//  the lamp, its radiance clamped as a surface's colour is. Whitted lights
	//  both ways, so a rectangle's back shows too; a sphere's inside is black
	if( scene.hasTracedLights() ){
		double tl;
		bool front;
		Light* l = scene.nearestLight( thisRay.get_origin(), thisRay.get_dir_norm(), t0,
				hitSurface ? hit.getT() : t1, tl, front );
		if( l ){
			if( !front && !l->isRect() ) return gmVector3( 0, 0, 0 );
			gmVector3 c = l->getColor() * ( M_PI / l->solidAngle( thisRay.get_origin() ) );
			c.clamp( 0.0, 1.0 );
			return c;
		}
	}

	// if we didn't hit anything
	if( hitSurface == NULL ){
		finalColor = scene.backgroundToward( thisRay.get_dir_norm() );
	}
	// let the fun begin!
	else{
		//gmVector3 dirNorm = thisRay.get_dir_norm(),
		//		  r = dirNorm - 2 * ( dot(dirNorm, hit.getNormal()) ) * hit.getNormal();
		
		// calculate the color at this hit location
		finalColor = scene.calcPointColor(hitSurface, thisRay, hit, 
				scene.eyeAt( time ), recDepth, time);
		
		// clamp the color between 0 and 1
		finalColor.clamp(0.0, 1.0);
	}

	return finalColor;
}

gmVector3 FourToThree(gmVector4* vec4){
	gmVector3 vec3;

	vec3[0] = (*vec4)[0];
	vec3[1] = (*vec4)[1];
	vec3[2] = (*vec4)[2];

	return vec3;
}

gmVector4 ThreeToFour(gmVector3* vec3){
	gmVector4 vec4;

	vec4[0] = (*vec3)[0];
	vec4[1] = (*vec3)[1];
	vec4[2] = (*vec3)[2];
	vec4[3] = 1.0;

	return vec4;
}

thread_local RngState tlsRng = { { 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL,
                                    0x94d049bb133111ebULL, 0x2545f4914f6cdd1dULL } };

//generates a psuedo-random double between 0.0 and 0.999...
double randDouble()
{
    return ( rngNext() >> 11 ) * ( 1.0 / 9007199254740992.0 );	// 53 bits
}

//generates a psuedo-random double between min and max
double randDouble(double min, double max)
{
    if (min>max){
        return randDouble()*(min-max)+max;
    }
    else{
        return randDouble()*(max-min)+min;
    }
}

// a random int in [min, max)
int randInt(int min, int max)
{
	if(min>max){
		return max + (int)( rngNext() % (uint64_t)(min-max) );
	}
	else{
		return min + (int)( rngNext() % (uint64_t)(max-min) );
	}
}
