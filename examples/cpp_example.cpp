#include "ChromaCrusher.hpp"
#include <iostream>
int main(){
    cc::Quantizer q({{0,0,0},{255,255,255},{255,0,0}});
    std::cout << unsigned(q.match({200,20,20}).index) << '\n';
}
