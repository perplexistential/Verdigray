// *************************************************************************
//    file: scene.h
//  author: Alex Morais
// purpose: Scene class to store all objects in the scene and lights
// created: 1-24-2007
// *************************************************************************

#ifndef SCENE_H
#define SCENE_H

#include <iostream>
#include <list>
#include <gm.h>
#include "surfaces.h"
#include "accel.h"

using namespace std;

#define DIR_LIGHT 2
#define POS_LIGHT 1

class Light{
	public:
		Light( );
		~Light();
		//void setVector( gmVector3 vec );
		gmVector3 getVector( void );
		void setColor( gmVector3 col );
		gmVector3 getColor( void );
		int getIdentity( void ){ return identity; }

		void read( std::istream& ins );
		const char* end_tag( void ){ return "end_light"; }

	protected:
		gmVector3 position;
		gmVector3 direction;
		gmVector3 color;

		int identity;
};

typedef list<surface_t*> surfaceList;
typedef list<Light*> lightList;

class Scene{
	public:
		Scene();
		~Scene();

		// ray parser function
		void read( std::istream& ins );
		//friend std::ostream& operator << ( std::ostream& os, const view_t& );
		const char* begin_tag() { return "begin_scene"; }
		const char* end_tag()   { return "end_scene"; }
		gmVector3 getBGColor( void ){ return currentBG; }
		//gmVector3 getBGColor1( void ){ return background1; }
		//gmVector3 getBGColor2( void ){ return background2; }
		void calcNextBGColor( int y, int numYPixels );
		bool getHasTwoColors( void ){ return hasTwoBGColors; }

		// the nearest surface 'ray' hits in [t0,t1] (NULL if none), through
		//  the accelerator set with setAccel() (see accel.h)
		surface_t* checkIntersections(ray_t& ray, double t0, double t1, 
				hit_t& hit, double time){
			return accel->closest(ray, t0, t1, hit, time);
		}

		// true if anything blocks 'ray' in [t0,t1] (shadow rays)
		bool occluded(ray_t& ray, double t0, double t1, double time){
			return accel->occluded(ray, t0, t1, time);
		}

		// the ray-query backend; set once after read(), before rendering
		void setAccel( Accel* a ){ accel = a; }
		Accel* getAccel( void ){ return accel; }

		// CalcColAtPoint functions ////////////////
		bool calcEdge(surface_t* surface, ray_t& ray, hit_t& hit);
		
		// copperplate engraving simulation - hatching lines
		gmVector3 calcHatching(surface_t* surface, ray_t& ray, hit_t& hit, 
				gmVector3 finalColor);

		// texture mapping
		gmVector3 calcTexColor(surface_t* surface, ray_t& ray, hit_t& hit);

		// Phong
		gmVector3 calcPhongColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, gmVector3 matColor, double time, 
				gmVector3 eye);

		gmVector3 calcReflectColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, int recDepth, int numRaysToCast, double time);

		gmVector3 calcRefractColor(material* surfaceMat, ray_t& ray,
				hit_t& hit, gmVector3 currentCol, int recDepth,
				int numRaysToCast, double time);
		////////////////////////////////////////////////////////////////////

		// Calculates the overall color at a point.
		// This includes the above functions beginning with "calc"
		gmVector3 calcPointColor(surface_t* surface, ray_t& ray, 
				hit_t& hit, gmVector3 eye, int recDepth, double time);

		// bends a ray's direction according to the refractive
		//  index
		bool refractRay(gmVector3 d, gmVector3 n, 
				double prevIndex, double nextIndex, 
				ray_t& t, double dDOTn);

		// returns the list of surfaces/lights in the scene
		surfaceList* getSurfaceList() { return &surfacesInScene; }
		lightList* getLightList() { return &lightsInScene; }

	private:
		list<surface_t*> surfacesInScene;
		list<Light*> lightsInScene;
		Accel* accel = NULL;

		gmVector3 background1;
		gmVector3 background2;
		gmVector3 currentBG;

		bool hasTwoBGColors;
};



#endif
