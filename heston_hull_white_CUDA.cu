#include <cmath>
#include <random>
#include <functional>
#include <iostream>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <chrono>

enum class VarianceReduction {
    None,
    Antithetic,
};

enum class HestonScheme {
    Naive,
    FTE,
    Milstein,

};

using enum VarianceReduction;
using enum HestonScheme;

template<auto theta>
struct HHWParameters {
    // Geometric Brownian Motion Parameters
    double S {}; // spot price
    double K {}; // strike price
    double T {}; // time to maturity (TTM)
    double q {}; // dividend yield
    // Heston Parameters
    double v {}; // initial variance 
    double kap {}; // volatility mean-reversion speed
    double th_v {}; // long run variance
    double xi {}; // volatility of volatility
    // Hull White Parameters
    double r0 {}; // initial interest rate
    double a {}; // interest rate mean reversion speed
    double nu {}; // interest rate volatility
    static inline constexpr auto th_r {theta}; // 
    // Correlation Factors
    double p_Sv {};
    double p_rS {};
    double p_vr{};
    // Constructor
    constexpr HHWParameters(double S, double K, double T, double q, 
        double v, double kap, double th_v, double xi,
        double r0, double a, double nu,
        double p_Sv, double p_rS, double p_vr) :
    S{S}, K{K}, T{T}, q{q}, 
    v{v}, kap{kap}, th_v{th_v}, xi{xi},
    r0{r0}, a{a}, nu{nu}, 
    p_Sv {p_Sv}, p_rS{p_rS}, p_vr{p_vr}
    {}
};

struct Options {
    double call {};
    double put {};
    
    Options()
    : call {}, put {}
    {}

    Options operator/ (double x) const
    {
        Options new_opt {};
        new_opt.call = this->call / x;
        new_opt.put = this->put / x;
        return new_opt;
    }
};

__device__ double2 operator*(const double m, const double2& v)
{
    double2 result {};
    result.x = v.x * m;
    result.y = v.y * m;
    return result;
}

__device__ double2 operator*(const double2& v, const double m)
{
    double2 result {};
    result.x = v.x * m;
    result.y = v.y * m;
    return result;
}

__device__ double2 operator+(const double2& v1, const double2& v2)
{
    double2 result {};
    result.x = v1.x + v2.x;
    result.y = v1.y + v2.y;
    return result;
}

__device__ double2 operator+(const double& a, const double2& v)
{
    double2 result {};
    result.x = a + v.x;
    result.y = a + v.y;
    return result;
}

__device__ double2 operator+(const double2& v, const double& a)
{
    double2 result {};
    result.x = a + v.x;
    result.y = a + v.y;
    return result;
}

__device__ double operator+=(double& lhs, const double2& rhs)
{
    lhs += rhs.x;
    lhs += rhs.y;
}

template<const int M, const int N, const HHWParameters& data, const VarianceReduction V=None, const HestonScheme H=FTE>
__global__ void hhw_monte_carlo_CUDA(double* call, double* put)
{
    constexpr double dt {data.T / static_cast<double>(N)};
    double sqrt_dt {sqrt(dt)};
    constexpr double K1 {1.0};
    constexpr double K2 {data.p_Sv};
    double K3 {sqrt(1.0 - K2 * K2)};
    constexpr double K4 {data.p_rS};
    constexpr double K5 {(data.p_vr - K2 * K4) / K3};
    double K6 {sqrt(1.0 - K4 * K4 - K5 * K5)};
    constexpr double K7 {0.25 * data.xi * data.xi}; // volatility factor Milstein

    curandStatePhilox4_32_10_t state;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    
    if constexpr (V == None)
    {
        if (i < M)
        {
            curand_init(1234ULL, i, 0ULL, &state);
            double S_t {data.S};
            double v_t {data.v};
            double r_t {data.r0};
            double I {};
            double t {};

            for (int j{0}; N % 2 == 0 ? (j < N) : (j < N - 1); j += 2)
            {
                double2 Z1 {curand_normal2_double(&state);};
                double2 Z2 {curand_normal2_double(&state);};
                double2 Z3 {curand_normal2_double(&state);};

                double2 Zs {K1 * sqrt_dt * Z1 };
                double2 Zv {sqrt_dt * (K2 * Z1 + K3 * Z2) };
                double2 Zr {sqrt_dt * (K4 * Z1 + K5 * Z2 + K6 * Z3)};

                if constexpr(H == Naive)
                {
                    S_t += (r_t - data.q) * S_t * dt + sqrt(v_t) * S_t * Zs;
                    v_t += data.kap * (data.th_v - v_t) * dt + data.xi *  sqrt(v_t) * Zv;
                }
                else if constexpr(H == FTE)
                {
                    S_t += (r_t - data.q) * S_t * dt + sqrt(fmax(v_t, 0.0)) * S_t * Zs;
                    v_t += data.kap * (data.th_v - fmax(v_t, 0.0)) * dt + data.xi *  sqrt(fmax(v_t, 0.0)) * Zv;
                }
                else
                {
                    S_t += (r_t - data.q) * S_t * dt + sqrt(fmax(v_t, 0.0)) * S_t * Zs + 0.5 * S_t * fmax(v_t, 0.0) * (Zs * Zs - dt);
                    v_t += data.kap * (data.th_v - fmax(v_t, 0.0)) * dt + data.xi *  sqrt(fmax(v_t, 0.0)) * Zv + K7 * (Zv * Zv - dt);
                }
                
                r_t += data.a * (data.th_r(t) - r_t) * dt + data.nu * Zr; 
                I += dt * r_t;
                t += dt;
            }

            const double df {exp(-I)}; // discount factor
            option.call +=  df * fmax(S_t - data.K, 0.0);
            option.put +=  df * fmax(data.K - S_t, 0.0);
        }

        
        return option / static_cast<double>(M);
    }

    else if constexpr (V == Antithetic)
    {
        for (int i {0}; i < M; i += 4)
        {
            curand_init(1234ULL, i, 0ULL, &state);


            double2 S_t1 {data.S, data.S};
            double2 S_t2 {data.S, data.S};
            double2 v_t1 {data.v, data.v};
            double2 v_t2 {data.v, data.v};
            double2 r_t1 {data.r0, data.r0};
            double2 r_t2 {data.r0, data.r0};

            double2 I1 {};
            double2 I2 {};
            double2 t {};

            for (int j{0}; j < N; ++j)
            {
                double2 Z1 {curand_normal2_double(&state);};
                double2 Z2 {curand_normal2_double(&state);};
                double2 Z3 {curand_normal2_double(&state);};

                double2 Zs {K1 * Z1 * sqrt_dt};
                double2 Zv {(K2 * Z1 + K3 * Z2) * sqrt_dt};
                double2 Zr {(K4 * Z1 + K5 * Z2 + K6 * Z3) * sqrt_dt};
                if constexpr(H == Naive)
                {
                    S_t1 += (r_t1 - data.q) * S_t1 * dt + sqrt(v_t1) * S_t1  * Zs;
                    S_t2 += (r_t2 - data.q) * S_t2 * dt - sqrt(v_t2) * S_t2 * Zs;

                    v_t1 += data.kap * (data.th_v - v_t1) * dt + data.xi  * sqrt(v_t1) * Zv;
                    v_t2 += data.kap * (data.th_v - v_t2) * dt - data.xi * sqrt(v_t2) * Zv;
                }
                else if constexpr(H == FTE)
                {
                    S_t1 += (r_t1 - data.q) * S_t1 * dt + sqrt(fmax(v_t1, 0.0)) * S_t1  * Zs;
                    S_t2 += (r_t2 - data.q) * S_t2 * dt - sqrt(fmax(v_t2, 0.0)) * S_t2  * Zs;

                    v_t1 += data.kap * (data.th_v - fmax(v_t1, 0.0)) * dt + data.xi  * sqrt(fmax(v_t1, 0.0)) * Zv;
                    v_t2 += data.kap * (data.th_v - fmax(v_t2, 0.0)) * dt - data.xi  * sqrt(fmax(v_t2, 0.0)) * Zv;
                }
                else
                {
                    S_t1 += (r_t1 - data.q) * S_t1 * dt + sqrt(fmax(v_t1, 0.0)) * S_t1 * Zs + 0.5 * S_t1 * fmax(v_t1, 0.0)  * (Zs * Zs - dt);
                    S_t2 += (r_t2 - data.q) * S_t2 * dt - sqrt(fmax(v_t2, 0.0)) * S_t2 * Zs + 0.5 * S_t2 * fmax(v_t2, 0.0) * (Zs * Zs - dt);
                    
                    v_t1 += data.kap * (data.th_v - fmax(v_t1, 0.0)) * dt + data.xi * sqrt(fmax(v_t1, 0.0)) * Zv + K7 * (Zv * Zv - dt);
                    v_t2 += data.kap * (data.th_v - fmax(v_t2, 0.0)) * dt - data.xi * sqrt(fmax(v_t2, 0.0)) * Zv + K7 * (Zv * Zv - dt);
                }
                
                r_t1 += data.a * (data.th_r(t) - r_t1) * dt + data.nu * Zr; 
                r_t2 += data.a * (data.th_r(t) - r_t2) * dt - data.nu * Zr; 
                I1 += r_t1 * dt;
                I2 += r_t2 * dt;
                t += dt;
            }

            const double2 df1 {exp(-I1.x), exp(-I1.y)};
            const double2 df2 {exp(-I2.x), exp(-I2.y)};

            option.call += df1 * fmax(S_t1 - data.K, 0.0);
            option.call += df2 * fmax(S_t2 - data.K, 0.0);
            option.put += df1 * fmax(data.K - S_t1, 0.0);
            option.put += df2 * fmax(data.K - S_t2, 0.0);
        }

        if constexpr (M % 4 == 1 || M % 4 == 3)
        {
            double S_t {data.S};
            double v_t {data.v};
            double r_t {data.r0};
            double I {};
            double t {};


            curand_init(1234ULL, 2 * M, 0ULL, &state);

            for (int j{0}; j < N; ++j)
            {
                double Z1 {curand_normal_double(&state)};
                double Z2 {curand_normal_double(&state)};
                double Z3 {curand_normal_double(&state)};

                double Zs {K1 * Z1 * sqrt_dt};
                double Zv {(K2 * Z1 + K3 * Z2) * sqrt_dt};
                double Zr {(K4 * Z1 + K5 * Z2 + K6 * Z3) * sqrt_dt};

                if constexpr(H == Naive)
                {
                    S_t += (r_t - data.q) * S_t * dt + sqrt(v_t) * S_t * Zs;
                    v_t += data.kap * (data.th_v - v_t) * dt + data.xi * sqrt(v_t) * Zv;
                }
                else if constexpr(H == FTE)
                {
                    S_t += (r_t - data.q) * S_t * dt + sqrt(fmax(v_t, 0.0)) * S_t * Zs;
                    v_t += data.kap * (data.th_v - fmax(v_t, 0.0)) * dt + data.xi * sqrt(fmax(v_t, 0.0)) * Zv;
                }
                else
                {
                    S_t += (r_t - data.q) * S_t * dt + sqrt(fmax(v_t, 0.0)) * S_t * Zs + 0.5 * S_t * fmax(v_t, 0.0) * (Zs * Zs - dt);                    
                    v_t += data.kap * (data.th_v - fmax(v_t, 0.0)) * dt + data.xi * sqrt(fmax(v_t, 0.0)) * Zv + K7 * (Zv * Zv - dt);
                }      
                    r_t += data.a * (data.th_r(t) - r_t) * dt + data.nu * Zr; 
                    I += r_t * dt;
                    t += dt;
                }

            const double df {exp(-I)};

            option.call += df * fmax(S_t - data.K, 0.0);
            option.put += df * fmax(data.K - S_t, 0.0);
        }

        if constexpr (M % 4 == 2 || M % 4 == 3)
        {
            curand_init(1234ULL, M, 0ULL, &state);

            double S_t1 {data.S};
            double v_t1 {data.v};
            double r_t1 {data.r0};
            double I1 {};

            double S_t2 {data.S};
            double v_t2 {data.v};
            double r_t2 {data.r0};
            double I2 {};

            double t {};

            for (int j{0}; j < N; ++j)
            {
                double Z1 {curand_normal_double(&state);};
                double Z2 {curand_normal_double(&state);};
                double Z3 {curand_normal_double(&state);};

                double Zs {K1 * Z1 * sqrt_dt};
                double Zv {(K2 * Z1 + K3 * Z2) * sqrt_dt};
                double Zr {(K4 * Z1 + K5 * Z2 + K6 * Z3) * sqrt_dt};
                
                double I1 {};
                double I2 {};
                double t {};

                if constexpr(H == Naive)
                {
                    S_t1 += (r_t1 - data.q) * S_t1 * dt + sqrt(v_t1) * S_t1  * Zs;
                    S_t2 += (r_t2 - data.q) * S_t2 * dt - sqrt(v_t2) * S_t2 * Zs;

                    v_t1 += data.kap * (data.th_v - v_t1) * dt + data.xi  * sqrt(v_t1) * Zv;
                    v_t2 += data.kap * (data.th_v - v_t2) * dt - data.xi * sqrt(v_t2) * Zv;
                }
                else if constexpr(H == FTE)
                {
                    S_t1 += (r_t1 - data.q) * S_t1 * dt + sqrt(fmax(v_t1, 0.0)) * S_t1  * Zs;
                    S_t2 += (r_t2 - data.q) * S_t2 * dt - sqrt(fmax(v_t2, 0.0)) * S_t2  * Zs;

                    v_t1 += data.kap * (data.th_v - fmax(v_t1, 0.0)) * dt + data.xi  * sqrt(fmax(v_t1, 0.0)) * Zv;
                    v_t2 += data.kap * (data.th_v - fmax(v_t2, 0.0)) * dt - data.xi  * sqrt(fmax(v_t2, 0.0)) * Zv;
                }
                else
                {
                    S_t1 += (r_t1 - data.q) * S_t1 * dt + sqrt(fmax(v_t1, 0.0)) * S_t1 * Zs + 0.5 * S_t1 * fmax(v_t1, 0.0)  * (Zs * Zs - dt);
                    S_t2 += (r_t2 - data.q) * S_t2 * dt - sqrt(fmax(v_t2, 0.0)) * S_t2 * Zs + 0.5 * S_t2 * fmax(v_t2, 0.0) * (Zs * Zs - dt);
                            
                    v_t1 += data.kap * (data.th_v - fmax(v_t1, 0.0)) * dt + data.xi * sqrt(fmax(v_t1, 0.0)) * Zv + K7 * (Zv * Zv - dt);
                    v_t2 += data.kap * (data.th_v - fmax(v_t2, 0.0)) * dt - data.xi * sqrt(fmax(v_t2, 0.0)) * Zv + K7 * (Zv * Zv - dt);
                }
                        
                r_t1 += data.a * (data.th_r(t) - r_t1) * dt + data.nu * Zr; 
                r_t2 += data.a * (data.th_r(t) - r_t2) * dt - data.nu * Zr; 
                
                I1 += r_t1 * dt;
                I2 += r_t2 * dt;
                t += dt; 
            }

            option.call += df * fmax(S_t1 - data.K, 0.0);
            option.put += df * fmax(data.K - S_t1, 0.0);

            option.call += df * fmax(S_t2 - data.K, 0.0);
            option.put += df * fmax(data.K - S_t2, 0.0);
        }
        
        return option / static_cast<double>(M);
    }
}

int main()
{
    constexpr double S {100.0}; // spot price
    constexpr double K {100.0}; // strike price
    constexpr double T {1.0}; // time to maturity (TTM)
    constexpr double q {0.02}; // dividend yield
    // Heston Parameters
    constexpr double v {0.04}; // initial variance 
    constexpr double kap {2.0}; // volatility mean-reversion speed
    constexpr double th_v {0.04}; // long run variance
    constexpr double xi {0.3}; // volatility of volatility
    // Hull White Parameters
    constexpr double r0 {0.03}; // initial interest rate
    constexpr double a {0.1}; // interest rate mean reversion speed
    constexpr double nu {0.01}; // interest rate volatility
    constexpr auto theta = [](double t){return 0.03;};
    // Correlation Factors
    constexpr double p_Sv {-0.7};
    constexpr double p_rS {0.2};
    constexpr double p_vr{-0.1};

    constexpr int N {250};
    constexpr int M {1000000};

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    
    
    constexpr HHWParameters<theta> h_data{S,K,T,q,v,kap,th_v,xi,r0,a,nu,p_Sv,p_rS,p_vr};
    
    constexpr HHWParameters* data {nullptr};

    double call {};
    double put {};

    cudaMalloc(reinterpret_cast<void**>(&data), sizeof(HHWParameters));
    cudamemcpy(data, &h_data, sizeof(HHWParameters), cudaMemcpyHostToDevice);

    hhw_monte_carlo_CUDA<M, N, data, None, Milstein><<<blocks, threads>>>(*call, *put);
    
    std::cout << "Naive with no Variance Reduction\n";
    std::cout << "Call Price:" << option_NN.call << '\n';
    std::cout << "Put Price:" <<  option_NN.put << '\n';

    std::cout << "\nFull Truncation Euler with no Variance Reduction\n";
    std::cout << "Call Price:" << option_NF.call << '\n';
    std::cout << "Put Price:" <<  option_NF.put << '\n';


    std::cout << "\nMilstein with no Variance Reduction\n";
    std::cout << "Call Price:" << option_NM.call << '\n';
    std::cout << "Put Price:" <<  option_NM.put << '\n';


    std::cout << "\nNaive with Anithetic Variates\n";
    std::cout << "Call Price:" << option_AN.call << '\n';
    std::cout << "Put Price:" <<  option_AN.put << '\n';


    std::cout << "\nFull Trunaction Euler with Anithetic Variates\n";
    std::cout << "Call Price:" << option_AF.call << '\n';
    std::cout << "Put Price:" <<  option_AF.put << '\n';


    std::cout << "\nMilstein with Anithetic Variates\n";
    std::cout << "Call Price:" << option_AM.call << '\n';
    std::cout << "Put Price:" <<  option_AM.put << '\n';

    return 0;
}
