// When a pixel has had enough samples: see stop_rule.h.

#include "stop_rule.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <thread>

static const int NEAR = 2;			// grain: the window's reach, pixels
static const int FAR = 4;			// dots: how far one sends its neighbours on
static const size_t PASS = 32768;	// a pass: at least about this many batches, if the round has them
static const double DARK = 1e-4;	// added to a brightness before it is inverted (exposed units)

// good has fine's dot limit: at 0.06 (twice its grain, as the others) the candle's wall
//  kept faint lone points
static const StopQuality QUALITIES[] = {
	{ "good",   0.03, 0.04 },
	{ "fine",   0.02, 0.04 },
	{ "finest", 0.01, 0.02 } };

const StopQuality* StopQuality::find( const std::string& name ){
	for( const StopQuality& q : QUALITIES )
		if( name == q.name ) return &q;
	return nullptr;
}

// work( row ) for every row, on the threads
template<class F> static void forRows( int threads, int rows, const F& work ){
	std::atomic<int> nextRow( 0 );
	auto run = [&]{ for( int y = nextRow++; y < rows; y = nextRow++ ) work( y ); };
	std::vector<std::thread> t;
	for( int i = 1; i < std::min( threads, rows ); i++ ) t.emplace_back( run );
	run();
	for( std::thread& w : t ) w.join();
}

int StopRule::roundMax( int samples ){
	const int s = std::max( (int)START * BATCH, std::min( samples, (int)LIMIT_MAX ) );
	return ( s + BATCH - 1 ) / BATCH * BATCH;
}

StopRule::StopRule( unsigned w, unsigned h, const StopQuality& q, int maxSamples, double timeLimit,
		double exposure, Display d, int nThreads )
	: W( w ), H( h ), Q( q ), maxN( roundMax( maxSamples ) / BATCH ), threads( std::max( 1, nThreads ) ),
	  limit( timeLimit ), scale( exposure ), display( d ), t0( std::chrono::steady_clock::now() ),
	  px( (size_t)w * h ), shows( px.size(), 0.0f ), want( px.size(), 0 ), lampDoes( px.size(), 0 ), over( px.size() ) {
	// tile by tile (16 x 16), and inside a tile in blocks of 8 x 4: near pixels trace
	//  together, on the GPU as on the CPU
	order.reserve( px.size() );
	for( int ty = 0; ty < H; ty += 16 )
		for( int tx = 0; tx < W; tx += 16 )
			for( int by = ty; by < std::min( ty + 16, H ); by += 4 )
				for( int bx = tx; bx < std::min( tx + 16, W ); bx += 8 )
					for( int y = by; y < std::min( by + 4, H ); y++ )
						for( int x = bx; x < std::min( bx + 8, W ); x++ )
							order.push_back( (uint32_t)( (size_t)y * W + x ) );
}

double StopRule::seconds( void ) const {
	return std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
}

static int sizeOf( size_t count ){ int k = 0;  while( k < 32 && count >> ( k + 1 ) ) k++;  return k; }

// a small pass is slower per pixel (a thread or a launch each), so ask one of the same size,
//  else the next larger: the first passes take every pixel, so there is one
double StopRule::speedFor( size_t count ) const {
	for( int k = sizeOf( count ); k < 33; k++ ) if( speeds[k] > 0 ) return speeds[k];
	return 0;
}

// 2, 3, 4, 6, 8, 12, 16 ... batches, up to the safety limit
int StopRule::next( int n ) const {
	if( n < START ) return START;
	int p = 1;
	while( 2 * p <= n ) p *= 2;
	return std::min( maxN, n < p + p / 2 ? p + p / 2 : 2 * p );
}

void StopRule::add( size_t i, const gmVector3& mean ){
	Pixel& p = px[i];
	for( int c = 0; c < 3; c++ ){
		const float v = (float)mean[c];
		p.sum[c] += v;  p.sq[c] += v * v;
		p.top[c] = p.n ? std::max( p.top[c], v ) : v;
	}
	p.n++;
}

void StopRule::addLamp( size_t i, const gmVector3& mean ){
	Pixel& p = lampPx[i];
	for( int c = 0; c < 3; c++ ){
		const float v = (float)mean[c];
		p.sum[c] += v;  p.sq[c] += v * v;  p.top[c] = std::max( p.top[c], v );
	}
}

bool StopRule::lampPass( void ){
	if( timeUp || lampN >= lampTo ) return false;
	lampStart = seconds();
	if( limit > 0 && round > 1 && lampStart + ( lampN ? lampSeconds / lampN : 0 ) > limit ){ timeUp = true;  return false; }
	return true;
}

void StopRule::lampDone( void ){
	lampN++;
	lampNew = true;
	lampSeconds += seconds() - lampStart;
}

static inline bool finite3( const float v[3] ){
	return std::isfinite( v[0] ) && std::isfinite( v[1] ) && std::isfinite( v[2] );
}

bool StopRule::look( int x0, int y0, Seen& s ) const {
	const Pixel& me = px[(size_t)y0 * W + x0];
	if( !finite3( me.sum ) || !finite3( me.sq ) ) return false;
	double inv[3] = { 0, 0, 0 }, var[3] = { 0, 0, 0 }, lampVar[3] = { 0, 0, 0 };
	const double kl = lampN ? 1.0 / lampN : 0.0;
	if( lampN && ( !finite3( lampPx[(size_t)y0 * W + x0].sum ) || !finite3( lampPx[(size_t)y0 * W + x0].sq ) ) ) return false;
	int cnt = 0;
	for( int y = std::max( 0, y0 - FAR ); y <= std::min( H - 1, y0 + FAR ); y++ )
		for( int x = std::max( 0, x0 - FAR ); x <= std::min( W - 1, x0 + FAR ); x++ ){
			const Pixel& p = px[(size_t)y * W + x];
			if( !finite3( p.sum ) || !finite3( p.sq ) ) continue;	// counted and reported, not spread
			const bool near = std::abs( x - x0 ) <= NEAR && std::abs( y - y0 ) <= NEAR;
			const double k = 1.0 / p.n;
			const Pixel* l = lampN ? &lampPx[(size_t)y * W + x] : nullptr;
			if( l && ( !finite3( l->sum ) || !finite3( l->sq ) ) ) continue;
			for( int c = 0; c < 3; c++ ){
				const double m = p.sum[c] * k, ml = l ? l->sum[c] * kl : 0.0;
				s.x[c] = std::max( s.x[c], p.top[c] - m );
				if( l ) s.lampX[c] = std::max( s.lampX[c], l->top[c] - ml );
				if( near ){
					if( l ) lampVar[c] += std::max( 0.0, l->sq[c] * kl - ml * ml ) * lampN / std::max( 1, lampN - 1 );
					inv[c] += 1.0 / ( std::max( 0.0, m + ml ) * scale + DARK );
					var[c] += std::max( 0.0, p.sq[c] * k - m * m ) * p.n / std::max( 1, p.n - 1 );
				}
			}
			cnt += near;
		}
	for( int c = 0; c < 3; c++ ){
		s.m[c] = std::max( 0.0, cnt / inv[c] - DARK ) / scale;
		s.var[c] = var[c] / cnt;
		s.lampVar[c] = lampVar[c] / cnt;
	}
	return true;
}

double StopRule::left( const Seen& s, double n, double lamp ) const {
	const double kl = lamp > 0 ? 1.0 / lamp : 0.0;
	gmVector3 se, lo, x;
	for( int c = 0; c < 3; c++ ){
		se[c] = std::sqrt( s.var[c] / n + s.lampVar[c] * kl );
		lo[c] = std::max( 0.0, s.m[c] - se[c] );
		x[c] = std::max( s.x[c] / n, s.lampX[c] * kl );
	}
	const gmVector3 a = display( s.m + se ), b = display( lo ), d = display( s.m + x ), m = display( s.m );
	double grain = 0.0, dot = 0.0;
	for( int c = 0; c < 3; c++ ){
		grain = std::max( grain, std::fabs( a[c] - b[c] ) / 2.0 );
		dot = std::max( dot, d[c] - m[c] );
	}
	return std::max( grain / Q.grain, dot / Q.dot );
}

int StopRule::enough( const Seen& s, int n, double lamp ) const {
	if( left( s, maxN, lamp ) > 1.0 ) return maxN;
	for( int step = maxN; step > 0; step /= 2 )
		if( n + step < maxN && left( s, n + step, lamp ) > 1.0 ) n += step;
	return n;
}

// the test, for every pixel near one that took samples; the rest keep their answer. A
//  sample of the pixels still going also says how far they have to go (progress)
void StopRule::judge( void ){
	std::vector<uint8_t> fresh( px.size() );
	for( size_t i = 0; i < px.size(); i++ ) fresh[i] = want[i] > 0 || lampNew;
	lampNew = false;
	const int lampNext = lampN ? next( lampN ) : 0;		// the lamp paths' next level
	std::atomic<size_t> nOver( 0 ), bad( 0 ), asked( 0 ), hopeless( 0 ), hopelessThen( 0 ), needLamp( 0 );
	std::atomic<long long> toGo( 0 ), toGoThen( 0 );
	const uint32_t share = (uint32_t)( 4294967295.0 * std::min( 1.0, 30000.0 / std::max<size_t>( 1, over ) ) );
	forRows( threads, H, [&]( int y ){
		size_t o = 0, b = 0, ask = 0, hope = 0, hopeThen = 0, need = 0;
		long long go = 0, goThen = 0;
		for( int x = 0; x < W; x++ ){
			const size_t i = (size_t)y * W + x;
			bool changed = false;
			for( int qy = std::max( 0, y - FAR ); qy <= std::min( H - 1, y + FAR ) && !changed; qy++ )
				for( int qx = std::max( 0, x - FAR ); qx <= std::min( W - 1, x + FAR ) && !changed; qx++ )
					changed = fresh[(size_t)qy * W + qx];
			const bool estimate = (uint32_t)( i * 2654435761u ) <= share;
			if( changed || ( estimate && shows[i] > 1.0f ) ){
				Seen s;
				if( !look( x, y, s ) ){ shows[i] = NAN;  b++;  continue; }
				const int n = px[i].n;
				shows[i] = (float)left( s, n, lampN );
				if( lampNext > lampN ) lampDoes[i] = shows[i] > 1.0f && left( s, n, lampNext ) <= 1.0;
				if( shows[i] > 1.0f && estimate ){
					// the fewest batches that would do, by what has been seen so far
					const int e = enough( s, n, lampN );
					ask++;  go += std::max( 0, e - n );
					const bool never = left( s, maxN, lampN ) > 1.0;
					hope += never;
					if( lampNext > lampN ){		// and with more lamp paths
						goThen += lampDoes[i] ? 0 : std::max( 0, enough( s, n, lampNext ) - n );
						hopeThen += left( s, maxN, lampNext ) > 1.0;
						need += never && left( s, maxN, maxN ) <= 1.0;
					}
				}
			}
			else if( std::isnan( shows[i] ) ) b++;
			o += shows[i] > 1.0f;
		}
		nOver += o;  bad += b;  asked += ask;  hopeless += hope;  toGo += go;
		hopelessThen += hopeThen;  toGoThen += goThen;  needLamp += need;
	} );
	over = nOver;  notFinite = bad;
	const double each = asked ? (double)over / asked : 0.0;
	estAt = seconds();
	const double speed = speedFor( over );
	// more lamp paths: if they take less time than they save, or a pixel needs them (then up
	//  to a quarter of the time so far)
	const double lampCost = lampN ? lampSeconds / lampN * ( lampNext - lampN ) : 0;
	lampPays = lampNext > lampN && ( ( speed > 0 && ( toGo - toGoThen ) * each / speed > lampCost )
		|| ( needLamp > 0 && lampSeconds + lampCost < 0.25 * estAt ) );
	estOver = ( lampPays ? hopelessThen : hopeless ) * each / px.size();
	estLeft = speed > 0 ? ( lampPays ? toGoThen : toGo ) * each / speed + ( lampPays ? lampCost : 0 ) : -1;
}

bool StopRule::plan( void ){
	if( round > 0 ) judge();
	size_t most = 0, going = 0;
	if( !lampPx.empty() && !timeUp ) lampTo = round == 0 ? (int)START : lampPays ? next( lampN ) : lampN;
	const bool lampGoes = lampTo > lampN && !timeUp;
	for( size_t i = 0; i < px.size(); i++ ){
		const int n = px[i].n;
		want[i] = timeUp || ( round > 0 && ( !( shows[i] > 1.0f ) || ( lampGoes && lampDoes[i] ) ) ) ? 0 : next( n ) - n;
		most = std::max( most, (size_t)want[i] );
		levelN = std::max( levelN, n );
		going += want[i] > 0;
	}
	if( round > 0 && ( going || lampGoes ) ) progress( true );
	round++;
	passNo = 0;
	pixels.clear();
	if( !going ) return lampGoes;
	// the longest first, so that each pass is a stretch from the start of the list
	std::vector<size_t> at( most + 2, 0 );
	for( int w : want ) if( w ) at[most - w + 1]++;
	for( size_t k = 1; k < at.size(); k++ ) at[k] += at[k - 1];
	pixels.resize( going );
	for( uint32_t i : order ) if( want[i] ) pixels[at[most - want[i]]++] = i;
	return true;
}

size_t StopRule::pass( void ){
	if( timeUp ) return 0;
	const size_t c = std::partition_point( pixels.begin(), pixels.end(),
		[&]( uint32_t i ){ return want[i] > passNo; } ) - pixels.begin();
	passStart = seconds();
	passN = c && !oneBatch ? (int)std::min<size_t>( want[pixels[c - 1]] - passNo, std::max<size_t>( 1, PASS / c ) ) : 1;
	// the first START batches come whatever the limit: nothing can be judged before them
	const double speed = speedFor( c );
	if( c && limit > 0 && round > 1 && passStart + ( speed > 0 ? c * passN / speed : 0 ) > limit ){ timeUp = true;  return 0; }
	return c;
}

void StopRule::passDone( size_t count ){
	passNo += passN;
	traced += (long long)count * passN;
	speeds[sizeOf( count )] = (double)count * passN / std::max( 1e-6, seconds() - passStart );
	progress( false );
}

static std::string inWords( double s ){
	char b[32];
	if( s < 90 ) snprintf( b, sizeof( b ), "%.0f s", std::max( 1.0, s ) );
	else if( s < 5400 ) snprintf( b, sizeof( b ), "%.0f min", s / 60 );
	else snprintf( b, sizeof( b ), "%.1f hours", s / 3600 );
	return b;
}

static std::string percent( double share ){
	char b[32];
	snprintf( b, sizeof( b ), share > 0 && share < 0.001 ? "%.3f%%" : "%.1f%%", 100 * share );
	return b;
}

// a line when the samples a pixel have doubled, and at least once a minute
void StopRule::progress( bool roundOver ){
	const double now = seconds();
	if( !( roundOver && over && levelN >= 2 * saidN ) && now - lastSaid < 60 ) return;
	lastSaid = now;
	if( roundOver ) saidN = levelN;
	std::cerr << "quality " << Q.name << ": " << inWords( now ) << ", " << (long long)( samples() / px.size() )
		<< " samples per pixel so far, " << percent( 1.0 - (double)over / px.size() ) << " of the pixels done";
	if( estLeft >= 0 && over ){
		std::cerr << "; about " << inWords( estLeft - ( now - estAt ) ) << " left";
		if( limit > 0 && now + estLeft - ( now - estAt ) > limit ) std::cerr << " (the time limit comes first)";
		if( estOver > 0 )
			std::cerr << "; about " << percent( estOver ) << " will NOT get clean within the limit of " << maxN * BATCH << " samples";
	}
	std::cerr << std::endl;
}

bool StopRule::report( void ){
	int lo = maxN, hi = 0;
	std::vector<float> w;
	for( size_t i = 0; i < px.size(); i++ ){
		lo = std::min( lo, px[i].n );  hi = std::max( hi, px[i].n );
		if( shows[i] > 1.0f ) w.push_back( shows[i] );
	}
	char b[512];
	snprintf( b, sizeof( b ), "quality %s: %.0f samples per pixel on average (%d to %d), %.1f s", Q.name,
		samples() / px.size(), lo * BATCH, hi * BATCH, seconds() );
	std::cerr << b << ( w.empty() && !notFinite ? ": clean" : "" ) << std::endl;
	if( lampN ){
		snprintf( b, sizeof( b ), "lamp paths: %d per pixel, %.1f s of it", lampN * (int)BATCH, lampSeconds );
		std::cerr << b << std::endl;
	}
	if( notFinite )
		std::cerr << "NOT CLEAN: " << notFinite << " pixels hold a value that is not a number (a fault in the scene or in mray)" << std::endl;
	if( w.empty() ) return !notFinite;
	std::sort( w.begin(), w.end() );
	char why[96];
	if( timeUp ) snprintf( why, sizeof( why ), "the time limit of %g s (--time-limit)", limit );
	else snprintf( why, sizeof( why ), "the safety limit of %d samples per pixel (--max-samples)", maxN * BATCH );
	// shows is in units of what is allowed; as grain, a share of white
	snprintf( b, sizeof( b ), "NOT CLEAN: %s of the pixels (%zu) still show more grain or dots than `quality %s` allows; stopped by %s."
		" They stand at %.1f times what it allows (the worst of them %.1f times)",
		percent( (double)w.size() / px.size() ).c_str(), w.size(), Q.name, why, (double)w[w.size() / 2], (double)w.back() );
	std::cerr << b << std::endl;
	return false;
}
