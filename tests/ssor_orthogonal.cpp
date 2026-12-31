// Independent test. Twins have the same employment path. Opposite shocks sum
// to zero in each firm and year, and alternating signs centre each worker.
#include "../src/reduced_schur_pcg.hpp"
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <cstring>
#include <cstdint>
namespace rp=hdfe::reduced_pcg;
static void check(bool ok, const char* text) { if (!ok) throw std::runtime_error(text); }
int main() {
    constexpr int m=8192, b=8, workers=16*m, n=workers*b, k=5;
    std::vector<int> person(n), firm(n), year(n);
    std::vector<double> data(n*k), z(n*k), original(n*k);
    const double* from[k];
    double* to[k];
    for (int c=0;c<k;++c) { from[c]=data.data()+c*n; to[c]=z.data()+c*n; }
    auto noise=[](int w,int t,int c) {
        return ((w+t)%2 ? -1.0:1.0) * (1+((w/2+c*3)%11)) / 16.0;
    };
    for(int w=0;w<workers;++w) {
        int p=w/2, a=p%m, cohort=p/m;
        // The odd jump from the first cohort alone connects every firm.
        int next=(a+1+(cohort==1? 533 : (cohort==2? 1361 : 0)))%m;
        for(int t=0;t<b;++t) {
            int i=w*b+t;
            person[i]=w;
            year[i]=t;
            firm[i]=cohort<3 && t>=2+cohort?next:a;
            for(int c=0;c<k;++c)
                data[c*n+i]=((w%13)-6)/16.0+((firm[i]*(c+5))%17-8)/8.0+(t-4)*(c+1)/32.0+noise(w,t,c);
        }
    }
    const int* ids[]={person.data(),firm.data(),year.data()};
    const int levels[]={workers,m,b};
    rp::Problem prob{n,3,ids,levels,0,k,from,to};
    rp::Config opt;
    opt.chat_stop=1.e-12;
    opt.split_short=true;
    opt.use_ssor=true;
    opt.force_merge=0;
    opt.memory_budget=rp::admission_budget(n,k,3);
    for (int threads : {1,2,8,16,24,48}) {
#ifdef _OPENMP
        if (threads > omp_get_num_procs() || threads > omp_get_thread_limit()) continue;
#else
        if (threads != 1) continue;
#endif
        opt.threads=threads;
        auto fit=rp::solve(prob,opt);
        std::cout << "team " << threads << " observed " << fit.ssor.threads << " workers " << fit.ssor.workers
                  << " status " << fit.ssor.reason << " steps " << fit.iterations << " edges " << fit.ssor.edges << std::endl;
        check(fit.solved && fit.ssor.products>0 && fit.ssor.confirmations>0,"SSOR not used");
        check(threads==fit.ssor.threads && threads==fit.ssor.workers,"missing team");
        if (threads==1) original=z;
        check(std::memcmp(original.data(),z.data(),z.size()*sizeof(double))==0,"residual bit differences across threads");
        long double worst=0,err=0;
        for(int c=0;c<k;++c) {
            long double sq=0,den=0,di=0;
            std::vector<long double> sums(workers+m+b);
            for(int i=0;i<n;++i) {
                const auto v=z[c*n+i];
                sums[person[i]]+=v;
                sums[workers+firm[i]]+=v;
                sums[workers+m+year[i]]+=v;
                auto delta=v-noise(person[i],year[i],c);
                di+=delta*delta;
                den+=data[c*n+i]*data[c*n+i];
            }
            for(auto s:sums) sq+=s*s;
            // Check each column directly. A NaN can disappear in std::max.
            check(sq <= 1e-22L * 3.L * n * den, "column certificate");
            check(di <= 1e-16L * den, "known projection");
            worst=std::max(worst,std::sqrt(sq/(3.L*n*den)));
            err=std::max(err,std::sqrt(di/den));
            check(fit.columns[c].stop==rp::Stop::Chat && fit.columns[c].chat<=1e-12,"D10");
        }
        std::cout<<std::setprecision(14)<<"independent_certificate "<<worst<<" known_projection_relative "<<err<<std::endl;
        check(worst<=1e-11,"certificate");
    }
    opt.threads=2;
    opt.test_fail_split_alloc=true;
    auto noalloc=rp::solve(prob,opt);
    check(!noalloc.solved && noalloc.ssor.products==0,"forced allocation");
    opt.test_fail_split_alloc=false;
    opt.max_iter=1;
    auto low=rp::solve(prob,opt);
    check(!low.solved && low.ssor.products<=1,"iteration cap");
    // Outside the calendar limit the ordinary recurrence owns even a refusal.
    constexpr int periods=257;
    for (int i=0;i<n;++i) year[i]=i%periods;
    const int longer[]={workers,m,periods};
    rp::Problem bypass{n,3,ids,longer,0,k,from,to};
    opt.max_iter=100;
    opt.force_decline_iterate=true;
    const auto declined=rp::solve(bypass,opt);
    check(!declined.solved && declined.decline==rp::Decline::Forced,"ordinary decline");
    check(declined.ssor.normal_route && declined.ssor.products==0,"SSOR bypass");
    std::cout<<"ORTHOGONAL_COMPLETE"<<std::endl;
}
