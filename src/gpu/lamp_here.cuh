// lamp_here.cuh: a piece of tracePath (programs.cu), included there in one of two places: before the light
//  samples with MRT_LAMP_ALL (mrt-180), whose weights ask for it, else after them
		// mrt-160 (path.cc): can a lamp path come here, by way of the same surfaces? lampG: the
		//  true normal on the camera's side; lampOn: lampQ if it goes on as matt
		float3 lampG = f3( 0 );
		bool lampOk = false;
		//  mrt-169: lampPc: seen directly and glossy, waxy, metal or traced layers: a lamp path
		//  joins here too, with the whole f; its weight takes the bounce's density (Surface::dens)
		float lampOn = 0.0f, lampPc = 0.0f;
#ifdef MRT_NEAR
		float nearHereK = 0.0f, nearRoughK = 0.0f;
#endif
#ifdef MRT_MESH_JOIN
		// seen through glass: as if seen directly from here on, with the merge's density
#ifdef MRT_LAMP_ALL
		// mrt-193 (path.cc lampMerged): or the lamp paths' hits near here are merged (merge_here.cuh), through any number of surfaces
		const bool mergeHere = params.merge.hits && eyeLen > 0 && !walkExit;
#else
		const bool mergeHere = false;
#endif
		const bool farHere = mergeHere && ( m.kind != MAT_PHONG || bs.aD > 0.0f || ( params.lamp.surf[surf].bits & LAMP_ROUGH ) ) && dot( ngFront ? gn : -gn, wo ) > 0.0f;
		if( farHere ) lampFirst = true;
#ifdef MRT_LAMP_ALL
		const int eyeWas = walkExit ? -1 : eyeLen;		// mrt-193: a sharp mirror share goes on from it (programs.cu, after the bounce)
#endif
#ifdef MRT_IMAGE_BODIES
		const int ptsWas = walkExit ? -1 : ptsLen >= 0 ? ptsLen : eyeLen < 0 ? -1 : eyeLen & ( EYE_MIRROR - 1 );		// (path.cc: and the points' way, by a narrow lobe too)
		ptsLen = -1;
#endif
		eyeLen = -1;
		eyeCode = 0;		// mrt-202
#endif
		const bool lampSeenHere = lampFirst;		// seen directly
#ifdef MRT_LAMP_ALL
		// mrt-207 (path.cc): its rough mirror share, weighed apart from the body. roughQ: the density of the camera's paths here, as lampPc or lampQ.
		//  Seen first, a wide one is lamp paths' too (roughJoin); a narrow one is passed, after the bounce
		bool roughJoin = false;
		float roughQ = 0.0f;
		float hairQ = 0.0f;		// mrt-206: likewise a hair's, in front of it (strand.h; seen through glass its light stays the camera's paths')
#endif
		if( lampSeenHere || lampQ > 0.0f ){
			const int bits = params.lamp.surf[surf].bits;
			lampG = ngFront ? gn : -gn;
			// mrt-207: relief has lamp paths too (path.cc `carved`): the face is asked of the normal without it, lamp::tilt and the densities
			//  take ns, f has the terminator. Its mirror share too (LAMP_RELIEF, LAMP_ROUGH), else that is the bounce's alone, and lampQ ends there
			lampOk = ( bits & ( LAMP_BASE | LAMP_GLOSSY ) ) && !walkExit && dot( lampG, wo ) > 0.0f;
			// (from behind a relief's normal all but a matt surface is seen by a lobe that is never drawn from the lamp's side: path.cc)
			if( relief && !( bits & LAMP_MATT ) && !lampSeenHere && dot( ns, wo ) <= 0.0f ) lampOk = false;
#ifdef MRT_LAMP_ALL
#define LAMP_SEEN_FROM ( params.media.fog ? lamp::seenFrom( LAMP_CAM( ps.time ), lampO, p, lampG ) * lampFogTr( lampO, d, tShell + tHit ) : lamp::seenFrom( LAMP_CAM( ps.time ), lampO, p, lampG ) )		// (mrt-211: from the camera's or the lens's point, not from a pane passed on the way; mrt-203: the fog on the way)
#elif defined( MRT_LAMP_LENS )
#define LAMP_SEEN_FROM lamp::seenFrom( LAMP_CAM( ps.time ), o, p, lampG )		// mrt-171 (a pinhole too)
#else
			float fx, fy;
#define LAMP_SEEN_FROM lamp::pixelDensity( params.lamp.cam, p, lampG, fx, fy )
#endif
#ifdef MRT_LAMP_GLOSS
			// mrt-176: past the first vertex a glossy or waxy one passes lampQ on, as a matt one
			if( lampOk && !lampSeenHere && ( bits & LAMP_BASE ) && ( bits & LAMP_GLOSSY ) && LAMP_NO_DYE( fl ) && LAMP_HAS_BODY( bs.aD ) LAMP_ALL_GLOSS )
				lampOn = lampQ;
			else
#endif
#ifdef MRT_LAMP_ALL
			// mrt-202: and a metal or traced layers; the weight stays the first vertex's (path.cc)
			if( lampOk && !lampSeenHere && !( bits & LAMP_BASE ) )
				lampOn = lampQ;
			else
#endif
			if( lampOk && ( bits & LAMP_MATT ) && bs.aD > 0.0f )
#ifdef MRT_NEAR
				lampOn = lampFirst ? LAMP_SEEN_FROM : NEAR_HERE && !walkExit ? nearjoin::shared( lampQ, nearK * params.places.K[nearjoin::EVEN], nearAt( nearX1, p, dot( lampG, wo ) ) ) : lampQ;		// mrt-212
#else
				lampOn = lampFirst ? LAMP_SEEN_FROM : lampQ;
#endif
			else if( lampOk && lampSeenHere && ( bits & LAMP_GLOSSY ) && LAMP_NO_DYE( fl ) && ( m.kind != MAT_PHONG || LAMP_HAS_BODY( bs.aD ) ) )
				lampPc = LAMP_SEEN_FROM;
#ifdef MRT_MESH_JOIN
			if( farHere ){
				if( lampOk && ( bits & LAMP_MATT ) && bs.aD > 0.0f ) lampOn = 1.0f;
				else if( lampOk && ( bits & LAMP_GLOSSY ) && LAMP_NO_DYE( fl ) && ( m.kind != MAT_PHONG || LAMP_HAS_BODY( bs.aD ) ) ) lampPc = 1.0f;
				else lampOn = lampPc = 0.0f;
				eyeFar = farAsk = lampOn > 0.0f || lampPc > 0.0f;
			}
#endif
#ifdef MRT_LAMP_ALL
			if( lampOk && ( bits & LAMP_ROUGH ) && bs.glossA > 0.0f && !( relief && !lampSeenHere && dot( ns, wo ) <= 0.0f ) ){		// (relief: path.cc roughOk)
				roughJoin = lampSeenHere && !surf::looksPast( bs.glossA );
				if( !lampSeenHere ) roughQ = lampQ;
				else if( roughJoin ) roughQ = farHere ? 1.0f : LAMP_SEEN_FROM;
				if( farHere && roughJoin ) eyeFar = farAsk = true;
			}
#endif
#ifdef MRT_LAMP_ALL
			if( ( bits & LAMP_HAIR ) && ngFront && !farHere ) hairQ = lampSeenHere ? LAMP_SEEN_FROM : lampQ;
#endif
#ifdef MRT_NEAR
			// mrt-212 (path.cc nearTo): x1 was joined to places here, and this is not matt: the density toward the lamp's side is in that too
			if( params.places.all && lampOn > 0.0f && !lampSeenHere && !( bits & LAMP_MATT ) && NEAR_HERE ){
				const float at = nearAt( nearX1, p, dot( lampG, wo ) );
				if( at > 0.0f ) nearHereK = nearK * params.places.K[nearjoin::OTHER] / at;
			}
			if( params.places.mirror && roughQ > 0.0f && !lampSeenHere && NEAR_HERE ){		// ... nor by its rough mirror share (nearRoughTo)
				const float at = nearAt( nearX1, p, dot( lampG, wo ) );
				if( at > 0.0f ) nearRoughK = nearK * params.places.K[nearjoin::OTHER] / at;
			}
#endif
			if( lampOn > 0.0f || lampPc > 0.0f ) bs.weighIn( m, toLinear( m.color ) );		// (before Surface::dens)
		}
