#include "ChromaCrusher.hpp"
#include <cstdio>
int main(){
    cc::Palette p{{0,0,0},{255,255,255}};
    cc::Quantizer q(p);
    if(q.match(p[1]).index!=1)return 1;
    cc::Trainer t;
    auto trained=t.train(p,2);
    if(trained.size()!=2)return 1;
    auto idx=q.quantize(p);
    if(idx.size()!=2||idx[0]!=0||idx[1]!=1)return 1;
    std::puts("PASS C++17 wrapper");
}
