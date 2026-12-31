// *************************************************************************
//    file: ahead.h
// purpose: mray --sequence --gpu --ahead: the next picture is made ready while the card draws this one.
//
//  Once a picture is ready for the card, the process copies itself (fork). The copy draws, writes the picture and ends; the
//  original goes on to the next line of the list. When that one is ready it waits for the copy, then makes the next: one
//  picture is drawn and at most one is ready. The copy has everything as it stood, so nothing is shared and nothing can
//  change under it, and a picture has the bytes it has without --ahead.
//
//  - The original never touches CUDA or OptiX: neither lives through a fork. So the card starts anew for each picture.
//  - Only the thread that forks lives on in the copy. It may start threads of its own, but nothing may be asked of the
//    pools of a library (Embree's, the denoiser's).
//  - Memory: the two share every page until one writes to it. What the original will write (surfaces that move, the next
//    tree) is there twice for as long as the copy holds it, so the copy lets go of what the card has (GpuRenderOptions::sent).
//  - A copy that fails does not end the sequence: its line is drawn again after the others, once; if that fails too the
//    program ends with 2.
//  - The next picture's files are read while this one is drawn, and a failed one's again at the end: they must stay until then.
//  - The copy is killed with the original, and the original does not end before its copy.
// *************************************************************************

#ifndef AHEAD_H
#define AHEAD_H

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <malloc.h>
#include <string>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

class Ahead {
	public:
		struct Shot { std::string line;  int number = -1, tries = 0; };		// a line of the list; number: the how manieth picture

		bool on = false;
		bool copy = false;			// this process is a copy
		bool lost = false;			// a picture failed twice

		// (the program ends before the list does, for an error: what was to be drawn again is named)
		~Ahead(){
			if( copy ) return;
			wait();
			for( const Shot& s : again ) std::cerr << "error: sequence: frame " << s.number << " is NOT drawn: the program ends early (" << s.line << ")" << std::endl;
		}
		// two processes write one log: whole lines only
		void begin( void ){
			on = true;
			signal( SIGCHLD, SIG_DFL );		// (ignored, as a caller may have it, there would be no word of how a copy ended)
			std::cerr << std::nounitbuf;
			setvbuf( stderr, NULL, _IOLBF, 1 << 16 );
		}
		// the copy that draws, if there is one, has ended and the card is free
		void wait( void ){
			if( child <= 0 ) return;
			int how = 0;
			pid_t got;
			while( ( got = waitpid( child, &how, 0 ) ) < 0 && errno == EINTR ) {}
			child = 0;
			if( got > 0 && WIFEXITED( how ) && WEXITSTATUS( how ) == 0 ) return;
			std::cerr << "error: sequence: frame " << shot.number << " was not drawn (" << shot.line << "): its process ";
			if( got < 0 ) std::cerr << "is not to be found";
			else if( WIFSIGNALED( how ) ) std::cerr << "was ended by signal " << WTERMSIG( how );
			else std::cerr << "ended with " << WEXITSTATUS( how );
			const bool more = ++shot.tries < 2;
			std::cerr << ( more ? "; it is drawn again after the others" : ", the second time: given up" ) << std::endl;
			if( more ) again.push_back( shot );
			else lost = true;
		}
		// the list is at its end: a line to be drawn again. False: none is left, and `lost` is known
		bool next( Shot& s ){
			wait();
			if( again.empty() ) return false;
			s = again.front();
			again.pop_front();
			return true;
		}
		// true in the copy. False in the original, or if there is no copy (failed)
		bool part( const Shot& s, bool& failed ){
			std::fflush( NULL );
			malloc_trim( 0 );
			const pid_t me = getpid(), p = fork();
			failed = p < 0;
			if( failed ){ std::cerr << "error: --ahead: frame " << s.number << " is NOT drawn: no second process: " << strerror( errno ) << std::endl;  return false; }
			if( p > 0 ){ child = p;  shot = s;  return false; }
			copy = true;
			child = 0;
			prctl( PR_SET_PDEATHSIG, SIGKILL );
			if( getppid() != me ) _exit( 3 );
			return true;
		}
		// the end of a copy: at once, for what the libraries do at an exit counts on threads that are not here
		int end( int with ){
			if( !copy ) return with;
			std::fflush( NULL );
			_exit( with );
		}

	private:
		pid_t child = 0;
		Shot shot;						// what it draws
		std::deque<Shot> again;
};

#endif
