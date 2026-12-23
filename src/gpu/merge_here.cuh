// merge_here.cuh: a piece of tracePath (programs.cu) in the MRT_LAMP_ALL IRs, right after lamp_here.cuh
		// mrt-193 (path.cc lampMerged, merge.h): this surface was seen through glass: the lamp paths' hits near it
		//  are merged (mergeLook). The density that stands for the pixel's, 1 / (pi rad^2), is all the camera's
		//  other makers of the path need, so nothing is looked up for them (farSeen is not asked)
		if( mergeHere && farAsk ){
			MergeAt a;
			a.p = p;  a.ns = ns;  a.lampG = lampG;
			a.eyeD = length( p - params.merge.eye );
			a.rad = merge::radius( params.merge.coef, eyeDist + tHit, a.eyeD );
			a.seen = merge::seen( a.rad );
			a.dShare = dShare;  a.surf = surf;  a.room = maxVertices - depth;  a.nS = nS;
			a.matt = lampOn > 0.0f;  a.laneSurf = laneSurf;  a.walked = false;
			farAsk = false;
			// (path.cc lookRad: through glass alone, for a walk that goes in here: the look where it comes out, below)
			if( a.seen > 0.0f && params.merge.wax && eyeWas < EYE_MIRROR ){ lookRad = a.rad;  lookSeen = a.seen; }
			float3 sum[4];
			if( a.seen > 0.0f && mergeLook( m, bs, a, kdX, f0X, sum ) ){
				float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
				addRadiance( L, c * ( a.seen / params.merge.paths ), rdepth );
			}
			lampOn *= a.seen;  lampPc *= a.seen;  lampQ *= a.seen;  walkQ *= a.seen;
		}
		// mrt-193 (path.cc walkLook): the same where a walk came out whose way in was looked at through glass alone.
		//  Eye, glass, wax, the walk, here, glass, lamp was the bounce's alone, at weight 1. The hits that ARRIVE
		//  within the first surface's radius of here: f is the light samples' here (bs is the white matt boundary's,
		//  initWalkExit), beta holds the walk, the weight is a matt surface's with the same 1 / (pi rad^2). The lamp
		//  straight onto this point is no hit (the lane's `straight`): it stays the light samples' and the bounce's
		//  (lampHere and lampDeep, programs.cu). A hit must leave the camera's path its two bounces (MERGE_MORE)
		if( walkLook && bounces < maxBounces ){
			MergeAt a;
			a.p = p;  a.ns = ns;  a.lampG = walkG;
			a.eyeD = length( p - params.merge.eye );
			a.rad = lookRad;  a.seen = lookSeen;
			a.dShare = dShare;  a.surf = surf;  a.room = maxVertices - depth;  a.nS = nS;
			a.matt = true;  a.laneSurf = laneSurf;  a.walked = true;
			float3 sum[4];
			if( mergeLook( m, bs, a, kdX, f0X, sum ) ){
				float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
				addRadiance( L, c * ( a.seen / params.merge.paths ), rdepth );
			}
		}
