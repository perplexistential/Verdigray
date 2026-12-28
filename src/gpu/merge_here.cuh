// merge_here.cuh: a piece of tracePath (programs.cu) in the MRT_LAMP_ALL IRs, right after lamp_here.cuh
		// mrt-193 (path.cc lampMerged, merge.h): this surface was seen through glass: the lamp paths' hits near it
		//  are merged (mergeLook). The density that stands for the pixel's, 1 / (pi rad^2), is all the camera's
		//  other makers of the path need
		// mrt-212 (path.cc `later`, surface.h narrowness): or this is a later surface, all before it were narrow for the path, and it collects
		//  those lamp paths for which it is wider than they. laterSeen: 1 / (pi rad^2) of its look
		const bool later = params.merge.widest && !lampSeenHere && lampCls > 0 && lampOk && lampOn > 0.0f;
		float laterSeen = 0.0f;
		if( ( mergeHere && farAsk ) || later ){
			MergeAt a;
			a.p = p;  a.ns = ns;  a.lampG = lampG;
			a.eyeD = length( p - params.merge.eye );
			a.rad = merge::radius( params.merge.coef, eyeDist + tHit, a.eyeD );
			a.seen = merge::seen( a.rad );
			a.dShare = dShare;  a.surf = surf;  a.room = maxVertices - depth;  a.nS = nS;  a.coloured = lambda > 0.0f;
			a.matt = lampOn > 0.0f && !later;  a.below = !params.merge.widest ? 0 : later ? lampCls : surf::NOWHERE + 1;  a.later = later;  MERGE_AT_X1( farHere && !later )  a.foggy = !later || lampFoggy;  a.laneSurf = laneSurf;  a.walked = false;  a.bounces = bounces;  a.own = !( params.lamp.surf[surf].bits & LAMP_EVEN );
#ifdef MRT_LAMP_SPECTRAL
			a.hero0 = hero0;
#endif
#ifdef MRT_IMAGE_BODIES
			a.pts = pts.go ? &pts : nullptr;
#endif
			if( later ) laterSeen = a.seen;
			else farAsk = false;
			// (path.cc lookRad: for a walk that goes in here: the look where it comes out, below)
			if( !later && a.seen > 0.0f ){ lookRad = a.rad;  lookSeen = a.seen; }
			float3 sum[4];
			const bool none = later && ( bounces >= maxBounces || depth + 1 >= maxVertices );		// (no bounce left for a hit, merge::Hit::more)
			for( int share = 0; share < 2 && !none; share++ ){		// the body, and its rough mirror share (mrt-207)
				a.rough = share == 1;
				if( !( a.seen > 0.0f && ( a.rough ? roughJoin : lampOn > 0.0f || lampPc > 0.0f ) && mergeLook( bs, a, colX, sum ) ) ) continue;
				float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
				addRadiance( L, c * ( a.seen / params.merge.paths ), rdepth );
			}
			if( !later ){ lampOn *= a.seen;  lampPc *= a.seen;  lampQ *= a.seen;  walkQ *= a.seen;  roughQ *= a.seen; }
		}
		// mrt-193 (path.cc walkLook): the same where a walk came out whose way in was looked at through glass or by mirror shares alone.
		//  Eye, glass, wax, the walk, here, glass, lamp was the bounce's alone, at weight 1. The hits that ARRIVE
		//  within the first surface's radius of here: f is the light samples' here (bs is the white matt boundary's,
		//  Bsdf::begin), beta holds the walk, the weight is a matt surface's with the same 1 / (pi rad^2). The lamp
		//  straight onto this point is no hit (the lane's `straight`): it stays the light samples' and the bounce's
		//  (lampHere and lampDeep, programs.cu). A hit must leave the camera's path its bounces, the walk's and the one here (merge::Hit::more)
		if( walkLook && bounces < maxBounces ){
			MergeAt a;
			a.p = p;  a.ns = ns;  a.lampG = walkG;
			a.eyeD = length( p - params.merge.eye );
			a.rad = lookRad;  a.seen = lookSeen;
			a.dShare = dShare;  a.surf = surf;  a.room = maxVertices - depth;  a.nS = nS;  a.coloured = lambda > 0.0f;
			a.matt = true;  a.laneSurf = laneSurf;  a.walked = true;  a.bounces = bounces;  a.rough = false;  a.own = !( params.lamp.surf[surf].bits & LAMP_EVEN );  a.below = 0;  a.later = a.foggy = false;  MERGE_AT_X1( false )
#ifdef MRT_LAMP_SPECTRAL
			a.hero0 = hero0;
#endif
#ifdef MRT_IMAGE_BODIES
			a.pts = nullptr;
#endif
			float3 sum[4];
			if( mergeLook( bs, a, colX, sum ) ){
				float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
				addRadiance( L, c * ( a.seen / params.merge.paths ), rdepth );
			}
		}
#ifdef MRT_SECOND
		// (path.cc, merge.h) the second look: the path left an x1 wide, and this matt surface lies far enough behind it: the hits
		//  that no light sample can bring, weighed as a matt surface's with this look's 1 / (pi rad^2)
		float seenX2 = 0.0f;
		if( x2On && !lampSeenHere && !walkExit && lampOn > 0.0f && ( params.lamp.surf[surf].bits & LAMP_MATT ) && x2Len >= x2Least ){
			MergeAt a;
			a.p = p;  a.ns = ns;  a.lampG = lampG;
			a.eyeD = length( p - params.merge.eye );
			a.rad = merge::radius( params.merge.coef, params.merge.secondWide * ( a.eyeD + x2Len ), a.eyeD );
			a.seen = seenX2 = merge::seen( a.rad );
			a.dShare = dShare;  a.surf = surf;  a.room = maxVertices - depth;  a.nS = nS;  a.coloured = lambda > 0.0f;
			a.matt = true;  a.laneSurf = laneSurf;  a.walked = false;  a.bounces = bounces;  a.rough = false;  a.own = !( params.lamp.surf[surf].bits & LAMP_EVEN );  a.below = 0;  a.later = a.foggy = false;
			a.leastX2 = INF;  a.x2 = true;
#ifdef MRT_IMAGE_BODIES
			a.pts = nullptr;
#endif
			float3 sum[4];
			if( seenX2 > 0.0f && mergeLook( bs, a, colX, sum ) ){
				float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
				addRadiance( L, c * ( a.seen / params.merge.paths ), rdepth );
			}
		}
#endif
