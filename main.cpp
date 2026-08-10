#include <iostream>
#include <vector>
#include <cmath>

// LINEAR: Ax + B
std::vector<float> linear(bool derivate, std::vector<float>& parameters, int start, int size, const std::vector<float>& x, const std::vector<float>& y, float& sum){
    if (derivate){
        std::vector<float> gradients(2);
        gradients[1] += sum;
        for (int i = start; i < start+size; i++){
            gradients[0] += sum*x[i];
        }
        return gradients;
    }else{
        for (int i = start; i < start+size; i++){
            sum += -2*(y[i]-(parameters[0]*x[i]+parameters[1]));
        }
    }
    
    return std::vector<float>{};
}

// SEN: A * sin(B * x + C) + D
std::vector<float> sen(bool derivate, std::vector<float>& parameters, int start, int size, const std::vector<float>& x, const std::vector<float>& y, float& sum){
    if (derivate){
        std::vector<float> gradients = {0,0,0,sum};
        
        float calc_sin = 0;
        float derivatesin = 0;
        float insidesin = 0;
        float sum_derivatesin = 0;
        for (int i = start; i < start+size; i++){
            insidesin = parameters[1]*x[i]+parameters[2];
            calc_sin = std::sin(insidesin);
            gradients[0] += sum*calc_sin;
            derivatesin = parameters[0] * std::cos(insidesin);
            sum_derivatesin = sum*derivatesin;
            gradients[1] += sum_derivatesin*x[i];
            gradients[2] += sum_derivatesin;
        }
        return gradients;
    }else{
        for (int i = start; i < start+size; i++){
            sum += -2*(y[i] - ((parameters[0]*std::sin(parameters[1]*x[i]+parameters[2])+parameters[3])));
        }
    }
    
    return std::vector<float>{};
}

// POT: A * B ** x
std::vector<float> growth(bool derivate, std::vector<float>& parameters, int start, int size, const std::vector<float>& x, const std::vector<float>& y, float& sum){
    if (derivate){
        std::vector<float> gradients = {0,0};
        float calc_exp = 0;
        float sum_calc_exp = 0;
        for (int i = start; i < start+size; i++){
            calc_exp = parameters[0] * pow(parameters[1], x[i]);
            sum_calc_exp = sum*calc_exp;
            gradients[0] += sum_calc_exp;
            gradients[1] += sum_calc_exp * x[i] / parameters[1];
        }
        return gradients;
    }else{
        for (int i = start; i < start+size; i++){
            sum += -2*(y[i]-(parameters[0] * pow(parameters[1], x[i])));
        }
    }
    
    return std::vector<float>{};
}

// EXP: A * x ** B
std::vector<float> ex(bool derivate, std::vector<float>& parameters, int start, int size, const std::vector<float>& x, const std::vector<float>& y, float& sum){
    if (derivate){
        std::vector<float> gradients = {0,0};
        float calc_exp = 0;
        float sum_calc_exp = 0;
        for (int i = start; i < start+size; i++){
            calc_exp = parameters[0] * pow(x[i], parameters[1]);
            sum_calc_exp = sum*calc_exp;
            gradients[0] += sum_calc_exp;
            gradients[1] += sum_calc_exp * log(x[i]);
        }
        return gradients;
    }else{
        for (int i = start; i < start+size; i++){
            sum += -2*(y[i]-(parameters[0] * pow(x[i], parameters[1])));
        }
    }
    
    return std::vector<float>{};
}

// LN: A * ln(x) + B
std::vector<float> ln(bool derivate, std::vector<float>& parameters, int start, int size, const std::vector<float>& x, const std::vector<float>& y, float& sum){
    if (derivate){
        std::vector<float> gradients = {0,sum};
        for (int i = start; i < start+size; i++){
            gradients[0] += sum*log(x[i]);
        }
        return gradients;
    }else{
        for (int i = start; i < start+size; i++){
            sum += -2*(y[i]-(parameters[0] * log(x[i]) + parameters[1]));
        }
    }
    
    return std::vector<float>{};
}

// QUAD: Ax**2 + Bx + C
std::vector<float> quad(bool derivate, std::vector<float>& parameters, int start, int size, const std::vector<float>& x, const std::vector<float>& y, float& sum){
    if (derivate){
        std::vector<float> gradients = {0,0,sum};
        for (int i = start; i < start+size; i++){
            double sum_x = sum*x[i];
            gradients[0] += sum_x*x[i];
            gradients[1] += sum_x;
        }
        return gradients;
    }else{
        for (int i = start; i < start+size; i++){
            sum += -2*(y[i]-(parameters[0]*x[i]*x[i] + parameters[1]*x[i] + parameters[2]));
        }
    }
    
    return std::vector<float>{};
}

std::vector<float> train(std::vector<float>& x,std::vector<float>& y, int epochs, std::vector<float> (*activation)(bool, std::vector<float>&, int, int, const std::vector<float>&, const std::vector<float>&, float&)){
    int sizebatch = x.size();
    
    int minibatch = sizebatch/100;
    if (minibatch < 1){
        minibatch = 1;
    }
    
    float learningrate = 0.0001;
    
    std::vector<float> parameters = {0.1, 0.1, 0.1, 0.1};
    std::vector<float> gradients = {0, 0, 0, 0};
    std::vector<float> gradientsvelocity = {0, 0, 0, 0};
    std::vector<float> gradientsquared = {0, 0, 0, 0};
    
    int cycles = sizebatch/minibatch;
    float left_cycles = ((sizebatch)-(cycles*minibatch))/(float)(minibatch);
    
    float adamregulatormomentum = 0.9;
    float adamregulatorrmsprop = 0.99;
    
    for (int e = 0; e < epochs; e++){
        int minibatch_start = minibatch;
        for (int mini = 0; mini < sizebatch; mini=mini){
            float sum = 0;
            
            activation(false, parameters, mini, minibatch, x, y, sum);
            
            gradients = activation(true, parameters, mini, minibatch, x, y, sum);
            for(int g = 0; g < gradients.size(); g++){
                double gradientpromedium = gradients[g]/minibatch;
                gradientsvelocity[g] = gradientsvelocity[g]*0.9 + gradientpromedium*0.1;
                gradientsquared[g] = gradientsquared[g]*0.99 + gradientpromedium*gradientpromedium*0.01;
                
                double learningratenew = learningrate/(sqrt(gradientsquared[g]/(1.0-adamregulatorrmsprop))+1e-8);
                parameters[g] -= gradientsvelocity[g]/(1.0-adamregulatormomentum)*learningratenew;
            }
            
            adamregulatormomentum *= 0.9;
            adamregulatorrmsprop *= 0.99;
            
            mini+=minibatch;
            if (mini == cycles*minibatch && left_cycles > 0){
                minibatch = sizebatch - (mini);
            }
        }
        minibatch = minibatch_start;
    }
    return parameters;
}

int main() {
    // el dataset que quise probar contra GeoGebra (es de mi clase de física)
    //std::vector<float> x = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0};
    //std::vector<float> y = {-0.03, -0.06, -0.09, -0.12, -0.14, -0.16, -0.18, -0.19, -0.2, -0.2, -0.2, -0.19, -0.18, -0.16, -0.14, -0.12, -0.09, -0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12, 0.14, 0.16, 0.18, 0.19, 0.198, 0.2, 0.198, 0.19, 0.18, 0.16, 0.14, 0.12, 0.09, 0.06, 0.03, 0.0, -0.03, -0.06, -0.09, -0.12, -0.14, -0.16, -0.18, -0.19, -0.198, -0.2};
    
    // data set para comparar las funciones 
    std::vector<float> x = {-1, 0, 2, 3};
    std::vector<float> y = {-3, -1, 3, 5};
    // (esta es para la de crecimiento (no llega a negativos ni de x ni de y)
    // (la exponencial no llega a negativos de la y)
    // (la logaritmica no llega a negativos de la x)
    // std::vector<float> x = {2, 3};
    // std::vector<float> y = {3, 5};

    std::cout << "START\n";
    
    // posibles funciones:
    // QUAD: Ax**2 + Bx + C (cuadrática)
    // LN: A * ln(x) + B (logaritmo natural)
    // LINEAR: Ax + B (linear)
    // SEN: A * sin(B * x + C) + D (sinusoidal)
    // POT: A * B ** x (crecimiento)
    // EXP: A * x ** B (exponencial)

    std::vector<float> values = train(x, y, 25000, quad);

    std::cout << " A: " << values[0] << " B: " << values[1] << "\n";
    std::cout << " C: " << values[2] << " D: " << values[3] << "\n";
    return 0;
}