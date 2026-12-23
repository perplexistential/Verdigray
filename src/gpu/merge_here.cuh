// merge_here.cuh: a piece of tracePath (programs.cu) in the MRT_LAMP_ALL IRs, right after lamp_here.cuh
		// mrt-193 (path.cc lampMerged, merge.h): this surface was seen through glass. Every lamp path's hit
		//  within rad of here stands for a lamp path that came here: its light toward the camera, weighed
		//  as a joined one's with 1 / (pi rad^2) in the place of the pixel's density. That number is all
		//  the camera's other makers of the path need, so nothing is looked up for them (farSeen is not
		//  asked). The hit must lie on this surface, lit from the side seen, and the whole path be one the
		//  camera's bounces could make (vertices).
		//  The hits of a bucket stand in the order the lamp paths' threads kept them in, which no two runs
		//  share. One or two are added as they come (a + b is b + a); three or more are gone through a
		//  second time and added in whole steps of their largest term x 2^-40, so the order changes nothing
		if( mergeHere && farAsk ){
			const GpuMerge& MG = params.merge;
			const float eyeD = length( p - MG.eye ), rad = merge::radius( MG.coef, eyeDist + tHit, eyeD ), seen = merge::seen( rad );
			farAsk = false;
			if( seen > 0.0f ){
				int lo, hi;
				merge::levelsNear( eyeD, rad, MG.ref, lo, hi );
				float3 sum[4] = { f3( 0 ), f3( 0 ), f3( 0 ), f3( 0 ) };		// lane 0, then the secondaries
				long long whole[4][3] = { { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 }, { 0, 0, 0 } };
				float top = 0.0f, steps = 0.0f;
				unsigned taken = 0, cells = 0, tried = 0;
				for( int round = 0; round < 2; round++ ){
					for( int l = lo; l <= hi; l++ ){
						const float inv = merge::levelInv( MG.inv0, l );
						const long long ax = merge::cellAt( p.x - rad, inv ), bx = merge::cellAt( p.x + rad, inv ),
							ay = merge::cellAt( p.y - rad, inv ), by = merge::cellAt( p.y + rad, inv ),
							az = merge::cellAt( p.z - rad, inv ), bz = merge::cellAt( p.z + rad, inv );
						for( long long z = az; z <= bz; z++ ) for( long long y = ay; y <= by; y++ ) for( long long x = ax; x <= bx; x++ ){
							if( round == 0 ) cells++;
							for( int i = MG.head[merge::bucketOf( x, y, z, l, MG.mask )]; i >= 0; ){
								const GpuMergeHit& h = MG.hits[i];
								i = h.next;
								if( round == 0 ) tried++;
								// (another cell may share the bucket: a hit is taken in its own cell only)
								if( (int)( h.bits >> 16 ) != l || merge::cellAt( h.p.x, inv ) != x || merge::cellAt( h.p.y, inv ) != y || merge::cellAt( h.p.z, inv ) != z ) continue;
								const float3 to = h.p - p;
								if( dot( to, to ) > rad * rad ) continue;
								if( h.surf != surf || (int)( h.bits & 65535u ) + depth >= maxVertices ) continue;
								const float ci = dot( ns, h.wi );
								if( !( ci > 0.0f && dot( h.wi, lampG ) > 0.0f ) ) continue;
								const float dens = lampOn > 0.0f ? 1.0f : lampSeen( m, bs, h.wi );
								if( !( dens > 0.0f ) ) continue;
								const float r = merge::ratio( lampPaths(), h.kF, seen, dens );
								if( !( r > 0.0f ) ) continue;
								const float w = lamp::share( r, 1.0f + h.sX );
								float3 e[4];
								e[0] = mul( evalF( h.wi ), h.power ) * w;
								for( int j = 0; j < nS; j++ ){
									if( laneSurf ){		// (mrt-102: lane j's kd and f0 in bs for the call, lane 0's put back)
										const float3 kd0 = bs.kd, f00 = bs.f0;
										bs.kd = kdX[j];  bs.f0 = f0X[j];
										e[j + 1] = mul( evalF( h.wi ), h.power ) * w;
										bs.kd = kd0;  bs.f0 = f00;
									}
									else e[j + 1] = e[0];
								}
								// (a term that is no number is left out, as path.cc's addRadiance leaves it: here it would also
								//  make the largest term, and with it the sum, depend on the order)
								bool whole3 = true;
								for( int j = 0; j <= nS; j++ ) if( !finite3( e[j] ) ) whole3 = false;
								if( !whole3 ) continue;
								if( round == 0 ){
									taken++;
									for( int j = 0; j <= nS; j++ ){ sum[j] += e[j];  top = fmaxf_( top, max3( e[j] ) ); }
								}
								else
									for( int j = 0; j <= nS; j++ ) for( int k = 0; k < 3; k++ )
										whole[j][k] += (long long)( comp( e[j], k ) * steps + 0.5f );
							}
						}
					}
					if( round == 1 || taken < 3 || !( top > 0.0f && top < 1e30f ) ) break;
					steps = 1099511627776.0f / top;		// 2^40 steps to the largest term
					if( steps > 1e30f ) steps = 1e30f;	// (light of no account: coarser steps, still whole)
				}
				if( steps > 0.0f )
					for( int j = 0; j <= nS; j++ ) sum[j] = f3( (float)whole[j][0], (float)whole[j][1], (float)whole[j][2] ) / steps;
				if( taken ){
					float3 c = nS == 0 ? mul( beta, sum[0] ) : mul( beta, sum[0] ) * cw0;
					for( int j = 0; j < nS; j++ ) c = c + mul( betX[j], sum[j + 1] ) * cwX[j];
					addRadiance( L, c * ( seen / MG.paths ), rdepth );
				}
				if( MG.counts ){
					atomicAdd( MG.counts + MERGE_ASKED, 1ull );
					atomicAdd( MG.counts + MERGE_TAKEN, (unsigned long long)taken );
					atomicAdd( MG.counts + MERGE_CELLS, (unsigned long long)cells );
					atomicAdd( MG.counts + MERGE_TRIED, (unsigned long long)tried );
				}
			}
			lampOn *= seen;  lampPc *= seen;  lampQ *= seen;  walkQ *= seen;
		}
