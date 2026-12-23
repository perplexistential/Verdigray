// lamp_here.cuh: a piece of tracePath (programs.cu), included there in one of two places: before the light
//  samples with MRT_LAMP_ALL (mrt-180), whose weights ask for it, else after them, where it was: the other IRs keep their code
		// mrt-160 (path.cc): can a lamp path come here, by way of the same surfaces? lampG: the
		//  true normal on the camera's side; lampOn: lampQ if it goes on as matt
		float3 lampG = f3( 0 );
		bool lampOk = false;
		//  mrt-169: lampPc: seen directly and glossy, waxy, metal or traced layers: a lamp path
		//  joins here too, with the whole f; its weight takes the bounce's density (lampSeen)
		float lampOn = 0.0f, lampPc = 0.0f;
#ifdef MRT_MESH_JOIN
		// mrt-174: seen through glass, and a lamp path finds this point from there: as if seen
		//  directly from here on, with that density (asked for when it is needed). Seen in one
		//  glass ball it is mrt-170's, below (LampTracer::ballTakes)
#ifdef MRT_LAMP_ALL
		// mrt-193 (path.cc lampMerged): or the lamp paths' hits near here are merged (merge_here.cuh), through any number of surfaces
		const bool mergeHere = params.merge.hits && eyeLen > 0 && !( lampBall >= 0 && !lampOpen ) && !walkExit;
#else
		const bool mergeHere = false;
#endif
		const bool farHere = mergeHere ? !relief && ( m.kind != MAT_PHONG || bs.aD > 0.0f ) && dot( ngFront ? gn : -gn, wo ) > 0.0f :
			eyeLen > 0 && eyeLen <= JOIN_MAX_LEN && !( lampBall >= 0 && !lampOpen ) && ( params.lamp.surf[surf].bits & LAMP_JOIN ) && !walkExit && !relief && bounces < maxBounces
				&& ( m.kind != MAT_PHONG || bs.aD > 0.0f ) && dot( ngFront ? gn : -gn, wo ) > 0.0f;
		if( farHere ){ lampFirst = true;  farD = p;  farSurf = surf;  farLen = eyeLen; }
#ifdef MRT_LAMP_ALL
		const int eyeWas = walkExit ? -1 : eyeLen;		// mrt-193: a sharp mirror share goes on from it (programs.cu, after the bounce)
#endif
		eyeLen = -1;
#endif
		const bool lampSeenHere = lampFirst || ( lampBall >= 0 && !lampOpen );		// directly or in a glass ball
		if( lampSeenHere || lampQ > 0.0f ){
			const int bits = params.lamp.surf[surf].bits;
			lampG = ngFront ? gn : -gn;
			lampOk = ( bits & ( LAMP_BASE | LAMP_GLOSSY ) ) && !walkExit && !relief && dot( lampG, wo ) > 0.0f;
#ifdef MRT_LAMP_LENS
#define LAMP_SEEN_FROM lamp::seenFrom( params.lampCam, o, p, lampG )		// mrt-171 (a pinhole too)
#else
			float fx, fy;
#define LAMP_SEEN_FROM lamp::pixelDensity( params.lamp.cam, p, lampG, fx, fy )
#endif
#ifdef MRT_LAMP_GLOSS
			// mrt-176: past the first vertex a glossy or waxy one passes lampQ on, as a matt one
			if( lampOk && !lampSeenHere && ( bits & LAMP_BASE ) && ( bits & LAMP_GLOSSY ) && !fl && bs.aD > 0.0f LAMP_ALL_GLOSS )
				lampOn = lampQ;
			else
#endif
			if( lampOk && ( bits & LAMP_MATT ) && bs.aD > 0.0f )
				lampOn = lampFirst ? LAMP_SEEN_FROM
					: lampSeenHere ? lampBallDensity( lampBall, p, lampD0, lampIn, dot( lampG, d ) ) : lampQ;
			else if( lampOk && lampSeenHere && ( bits & LAMP_GLOSSY ) && !fl && ( m.kind != MAT_PHONG || bs.aD > 0.0f ) )
				lampPc = lampFirst ? LAMP_SEEN_FROM
					: lampBallDensity( lampBall, p, lampD0, lampIn, dot( lampG, d ) );
#ifdef MRT_LAMP_ALL
			// mrt-197 (path.cc lampSeenAt): times this pixel's samples over the picture's; the lamp path asks the same
			if( lampSeenHere ){ const float own = blockShare( ps.pixel );  lampOn *= own;  lampPc *= own; }
#endif
#ifdef MRT_MESH_JOIN
			if( farHere ){
				if( lampOk && ( bits & LAMP_MATT ) && bs.aD > 0.0f ) lampOn = 1.0f;
				else if( lampOk && ( bits & LAMP_GLOSSY ) && !fl ) lampPc = 1.0f;
				else lampOn = lampPc = 0.0f;
				eyeFar = farAsk = lampOn > 0.0f || lampPc > 0.0f;
			}
#endif
		}
