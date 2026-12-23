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
			a.matt = lampOn > 0.0f;  a.laneSurf = laneSurf;
			farAsk = false;
			float3 sum[4];
			if( a.seen > 0.0f && mergeLook( m, bs, a, kdX, f0X, sum ) ){
				float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
				for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
				addRadiance( L, c * ( a.seen / params.merge.paths ), rdepth );
			}
			lampOn *= a.seen;  lampPc *= a.seen;  lampQ *= a.seen;  walkQ *= a.seen;
		}
