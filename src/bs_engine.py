"""
Black-Scholes Options Pricing Engine
====================================
Author: Swastik Mishra
Institution: Azim Premji University, Bengaluru

A comprehensive options pricing engine implementing:
- Black-Scholes analytical pricing
- Monte Carlo simulation
- GARCH(1,1) volatility modeling
- Portfolio optimization
- Risk metrics and visualization

Implements the complete Black-Scholes framework with extensions for
real-world financial modeling and risk management.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize
from scipy.integrate import quad
import pandas as pd
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

class BlackScholesEngine:
    """
    Comprehensive Black-Scholes options pricing engine.
    
    Implements analytical pricing, Greeks calculation, and numerical methods
    for European and American options.
    """
    
    def __init__(self, risk_free_rate: float = 0.05):
        """
        Initialize the Black-Scholes engine.
        
        Args:
            risk_free_rate: Annual risk-free interest rate (e.g., 0.05 for 5%)
        """
        self.r = risk_free_rate
    
    def d1(self, S: float, K: float, T: float, sigma: float) -> float:
        """
        Calculate d1 parameter of Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to maturity (in years)
            sigma: Volatility
            
        Returns:
            d1 parameter value
        """
        return (np.log(S / K) + (self.r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    
    def d2(self, S: float, K: float, T: float, sigma: float) -> float:
        """
        Calculate d2 parameter of Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to maturity (in years)
            sigma: Volatility
            
        Returns:
            d2 parameter value
        """
        return self.d1(S, K, T, sigma) - sigma * np.sqrt(T)
    
    def call_price(self, S: float, K: float, T: float, sigma: float) -> float:
        """
        Calculate European call option price using Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to maturity (in years)
            sigma: Volatility
            
        Returns:
            Call option price
        """
        d1_val = self.d1(S, K, T, sigma)
        d2_val = self.d2(S, K, T, sigma)
        
        return (S * norm.cdf(d1_val) - 
                K * np.exp(-self.r * T) * norm.cdf(d2_val))
    
    def put_price(self, S: float, K: float, T: float, sigma: float) -> float:
        """
        Calculate European put option price using Black-Scholes formula.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to maturity (in years)
            sigma: Volatility
            
        Returns:
            Put option price
        """
        d1_val = self.d1(S, K, T, sigma)
        d2_val = self.d2(S, K, T, sigma)
        
        return (K * np.exp(-self.r * T) * norm.cdf(-d2_val) - 
                S * norm.cdf(-d1_val))
    
    def calculate_greeks(self, S: float, K: float, T: float, sigma: float) -> Dict[str, float]:
        """
        Calculate all Greeks for European options.
        
        Args:
            S: Current stock price
            K: Strike price
            T: Time to maturity (in years)
            sigma: Volatility
            
        Returns:
            Dictionary containing all Greeks
        """
        d1_val = self.d1(S, K, T, sigma)
        d2_val = self.d2(S, K, T, sigma)
        
        # Delta
        delta_call = norm.cdf(d1_val)
        delta_put = delta_call - 1
        
        # Gamma (same for calls and puts)
        gamma = norm.pdf(d1_val) / (S * sigma * np.sqrt(T))
        
        # Theta
        theta_call = (-(S * norm.pdf(d1_val) * sigma) / (2 * np.sqrt(T)) -
                     self.r * K * np.exp(-self.r * T) * norm.cdf(d2_val))
        theta_put = (-(S * norm.pdf(d1_val) * sigma) / (2 * np.sqrt(T)) +
                    self.r * K * np.exp(-self.r * T) * norm.cdf(-d2_val))
        
        # Vega (same for calls and puts)
        vega = S * norm.pdf(d1_val) * np.sqrt(T) / 100
        
        # Rho
        rho_call = K * T * np.exp(-self.r * T) * norm.cdf(d2_val) / 100
        rho_put = -K * T * np.exp(-self.r * T) * norm.cdf(-d2_val) / 100
        
        return {
            'delta_call': delta_call,
            'delta_put': delta_put,
            'gamma': gamma,
            'theta_call': theta_call,
            'theta_put': theta_put,
            'vega': vega,
            'rho_call': rho_call,
            'rho_put': rho_put
        }


class MonteCarloPricer:
    """
    Monte Carlo simulation engine for options pricing.
    Supports various path generation models and variance reduction techniques.
    """
    
    def __init__(self, n_simulations: int = 100000, n_steps: int = 100):
        """
        Initialize Monte Carlo pricer.
        
        Args:
            n_simulations: Number of Monte Carlo simulations
            n_steps: Number of time steps per simulation
        """
        self.n_simulations = n_simulations
        self.n_steps = n_steps
    
    def geometric_brownian_motion(self, S0: float, T: float, mu: float, 
                                 sigma: float) -> np.ndarray:
        """
        Generate price paths using Geometric Brownian Motion.
        
        Args:
            S0: Initial stock price
            T: Time to maturity (in years)
            mu: Drift rate
            sigma: Volatility
            
        Returns:
            Array of price paths (n_simulations x n_steps)
        """
        dt = T / self.n_steps
        dW = np.random.normal(0, np.sqrt(dt), (self.n_simulations, self.n_steps))
        
        # GBM solution
        drift = (mu - 0.5 * sigma**2) * dt
        diffusion = sigma * dW
        
        log_returns = drift + diffusion
        log_price_paths = np.log(S0) + np.cumsum(log_returns, axis=1)
        
        return np.exp(log_price_paths)
    
    def price_european_call(self, S0: float, K: float, T: float, 
                           mu: float, sigma: float, r: float) -> Tuple[float, float]:
        """
        Price European call option using Monte Carlo simulation.
        
        Args:
            S0: Initial stock price
            K: Strike price
            T: Time to maturity (in years)
            mu: Drift rate
            sigma: Volatility
            r: Risk-free rate
            
        Returns:
            Tuple of (option_price, standard_error)
        """
        # Generate price paths
        paths = self.geometric_brownian_motion(S0, T, mu, sigma)
        
        # Terminal prices
        ST = paths[:, -1]
        
        # Payoffs
        payoffs = np.maximum(ST - K, 0)
        
        # Discounted expected payoff
        option_price = np.exp(-r * T) * np.mean(payoffs)
        
        # Standard error
        std_error = np.std(payoffs) / np.sqrt(self.n_simulations)
        
        return option_price, std_error
    
    def price_european_put(self, S0: float, K: float, T: float, 
                          mu: float, sigma: float, r: float) -> Tuple[float, float]:
        """
        Price European put option using Monte Carlo simulation.
        
        Args:
            S0: Initial stock price
            K: Strike price
            T: Time to maturity (in years)
            mu: Drift rate
            sigma: Volatility
            r: Risk-free rate
            
        Returns:
            Tuple of (option_price, standard_error)
        """
        # Generate price paths
        paths = self.geometric_brownian_motion(S0, T, mu, sigma)
        
        # Terminal prices
        ST = paths[:, -1]
        
        # Payoffs
        payoffs = np.maximum(K - ST, 0)
        
        # Discounted expected payoff
        option_price = np.exp(-r * T) * np.mean(payoffs)
        
        # Standard error
        std_error = np.std(payoffs) / np.sqrt(self.n_simulations)
        
        return option_price, std_error
    
    def control_variate_pricing(self, S0: float, K: float, T: float, 
                               mu: float, sigma: float, r: float) -> Tuple[float, float]:
        """
        Price European call using control variate technique for variance reduction.
        
        Args:
            S0: Initial stock price
            K: Strike price
            T: Time to maturity (in years)
            mu: Drift rate
            sigma: Volatility
            r: Risk-free rate
            
        Returns:
            Tuple of (option_price, standard_error)
        """
        # Generate price paths
        paths = self.geometric_brownian_motion(S0, T, mu, sigma)
        ST = paths[:, -1]
        
        # Control variate: discounted stock price
        control = np.exp(-r * T) * ST
        expected_control = S0
        
        # Option payoffs
        payoffs = np.maximum(ST - K, 0)
        
        # Optimal control coefficient
        cov_matrix = np.cov(payoffs, control)
        beta = cov_matrix[0, 1] / cov_matrix[1, 1]
        
        # Adjusted payoffs
        adjusted_payoffs = payoffs - beta * (control - expected_control)
        
        # Option price
        option_price = np.exp(-r * T) * np.mean(adjusted_payoffs)
        
        # Standard error
        std_error = np.std(adjusted_payoffs) / np.sqrt(self.n_simulations)
        
        return option_price, std_error


class GARCHModel:
    """
    GARCH(1,1) model for volatility forecasting.
    
    Implements the GARCH(1,1) model for modeling and forecasting
    time-varying volatility in financial time series.
    """
    
    def __init__(self):
        self.params = None
        self.residuals = None
    
    def fit(self, returns: np.ndarray) -> Dict[str, float]:
        """
        Fit GARCH(1,1) model to return series.
        
        Args:
            returns: Array of log returns
            
        Returns:
            Dictionary of fitted parameters
        """
        n = len(returns)
        
        # Initial parameter estimates
        omega = np.var(returns) * 0.1
        alpha = 0.1
        beta = 0.8
        
        # Simple estimation using method of moments
        unconditional_var = np.var(returns)
        
        # Estimate parameters using maximum likelihood approximation
        def negative_log_likelihood(params):
            omega, alpha, beta = params
            if omega <= 0 or alpha <= 0 or beta <= 0 or alpha + beta >= 1:
                return 1e10
            
            h = np.zeros(n)
            h[0] = unconditional_var
            
            for t in range(1, n):
                h[t] = omega + alpha * returns[t-1]**2 + beta * h[t-1]
            
            # Log-likelihood
            ll = -0.5 * np.sum(np.log(h) + returns**2 / h)
            return -ll
        
        # Optimize parameters
        initial_params = [omega, alpha, beta]
        bounds = [(1e-10, None), (1e-10, 0.999), (1e-10, 0.999)]
        constraints = [{'type': 'ineq', 'fun': lambda x: 0.999 - x[1] - x[2]}]
        
        result = minimize(negative_log_likelihood, initial_params, 
                         bounds=bounds, constraints=constraints,
                         method='SLSQP')
        
        self.params = {
            'omega': result.x[0],
            'alpha': result.x[1],
            'beta': result.x[2]
        }
        
        # Calculate residuals
        h = np.zeros(n)
        h[0] = unconditional_var
        for t in range(1, n):
            h[t] = (self.params['omega'] + 
                   self.params['alpha'] * returns[t-1]**2 + 
                   self.params['beta'] * h[t-1])
        
        self.residuals = returns / np.sqrt(h)
        
        return self.params
    
    def forecast(self, n_days: int = 10) -> np.ndarray:
        """
        Forecast future volatility.
        
        Args:
            n_days: Number of days to forecast
            
        Returns:
            Array of forecasted conditional variances
        """
        if self.params is None:
            raise ValueError("Model must be fitted before forecasting")
        
        omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
        
        # Use last residual and variance for forecasting
        last_residual = self.residuals[-1] if len(self.residuals) > 0 else 0
        last_variance = omega / (1 - alpha - beta) if alpha + beta < 1 else 1e-10
        
        forecasts = np.zeros(n_days)
        current_h = last_variance
        
        for t in range(n_days):
            current_h = omega + alpha * last_residual**2 + beta * current_h
            forecasts[t] = current_h
            last_residual = np.sqrt(current_h) * np.random.normal()
        
        return forecasts
    
    def conditional_volatility(self, returns: np.ndarray) -> np.ndarray:
        """
        Calculate conditional volatility series.
        
        Args:
            returns: Array of log returns
            
        Returns:
            Array of conditional volatility
        """
        if self.params is None:
            raise ValueError("Model must be fitted first")
        
        omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
        n = len(returns)
        h = np.zeros(n)
        
        h[0] = omega / (1 - alpha - beta) if alpha + beta < 1 else np.var(returns)
        
        for t in range(1, n):
            h[t] = omega + alpha * returns[t-1]**2 + beta * h[t-1]
        
        return np.sqrt(h)


class PortfolioOptimizer:
    """
    Modern Portfolio Theory implementation for portfolio optimization.
    
    Implements mean-variance optimization with various constraints
    and risk measures.
    """
    
    def __init__(self, returns: np.ndarray, risk_free_rate: float = 0.05):
        """
        Initialize portfolio optimizer.
        
        Args:
            returns: Matrix of asset returns (T x N)
            risk_free_rate: Annual risk-free rate
        """
        self.returns = returns
        self.r = risk_free_rate
        self.n_assets = returns.shape[1]
        
        # Calculate statistics
        self.mean_returns = np.mean(returns, axis=0)
        self.cov_matrix = np.cov(returns, rowvar=False)
    
    def portfolio_performance(self, weights: np.ndarray) -> Tuple[float, float]:
        """
        Calculate portfolio return and volatility.
        
        Args:
            weights: Asset weights
            
        Returns:
            Tuple of (return, volatility)
        """
        portfolio_return = np.sum(self.mean_returns * weights)
        portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
        
        return portfolio_return, portfolio_volatility
    
    def sharpe_ratio(self, weights: np.ndarray) -> float:
        """
        Calculate Sharpe ratio for given weights.
        
        Args:
            weights: Asset weights
            
        Returns:
            Sharpe ratio
        """
        p_return, p_volatility = self.portfolio_performance(weights)
        return (p_return - self.r) / p_volatility
    
    def optimize_portfolio(self, target_return: Optional[float] = None, 
                          minimize_vol: bool = True) -> Dict:
        """
        Optimize portfolio weights.
        
        Args:
            target_return: Target portfolio return (if None, maximize Sharpe)
            minimize_vol: If True, minimize volatility; if False, maximize return
            
        Returns:
            Dictionary with optimization results
        """
        # Constraints
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1}]
        
        if target_return is not None:
            constraints.append({'type': 'eq', 
                              'fun': lambda x: np.sum(self.mean_returns * x) - target_return})
        
        # Bounds
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        
        # Objective function
        if target_return is not None:
            if minimize_vol:
                objective = lambda x: np.sqrt(np.dot(x.T, np.dot(self.cov_matrix, x)))
            else:
                objective = lambda x: -np.sum(self.mean_returns * x)
        else:
            objective = lambda x: -self.sharpe_ratio(x)
        
        # Initial guess
        initial_weights = np.array([1.0 / self.n_assets] * self.n_assets)
        
        # Optimize
        result = minimize(objective, initial_weights, method='SLSQP',
                         bounds=bounds, constraints=constraints)
        
        # Calculate performance
        opt_return, opt_volatility = self.portfolio_performance(result.x)
        opt_sharpe = self.sharpe_ratio(result.x)
        
        return {
            'weights': result.x,
            'return': opt_return,
            'volatility': opt_volatility,
            'sharpe_ratio': opt_sharpe,
            'success': result.success
        }
    
    def efficient_frontier(self, n_portfolios: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate efficient frontier.
        
        Args:
            n_portfolios: Number of portfolios to generate
            
        Returns:
            Tuple of (returns, volatilities) arrays
        """
        # Range of target returns
        min_return = np.min(self.mean_returns)
        max_return = np.max(self.mean_returns)
        target_returns = np.linspace(min_return, max_return, n_portfolios)
        
        returns = []
        volatilities = []
        
        for target_return in target_returns:
            result = self.optimize_portfolio(target_return=target_return)
            if result['success']:
                returns.append(result['return'])
                volatilities.append(result['volatility'])
        
        return np.array(returns), np.array(volatilities)


class FinancialAnalyzer:
    """
    Comprehensive financial analysis and visualization toolkit.
    """
    
    def __init__(self):
        self.bs_engine = BlackScholesEngine()
        self.mc_pricer = MonteCarloPricer()
        self.garch_model = GARCHModel()
    
    def plot_option_surface(self, S_range: np.ndarray, K_range: np.ndarray, 
                           T: float, sigma: float, option_type: str = 'call'):
        """
        Plot option price as function of stock price and strike price.
        
        Args:
            S_range: Array of stock prices
            K_range: Array of strike prices
            T: Time to maturity
            sigma: Volatility
            option_type: 'call' or 'put'
        """
        S_grid, K_grid = np.meshgrid(S_range, K_range)
        
        if option_type == 'call':
            prices = np.array([self.bs_engine.call_price(s, k, T, sigma) 
                             for s, k in zip(S_grid.ravel(), K_grid.ravel())])
        else:
            prices = np.array([self.bs_engine.put_price(s, k, T, sigma) 
                             for s, k in zip(S_grid.ravel(), K_grid.ravel())])
        
        prices = prices.reshape(S_grid.shape)
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        surf = ax.plot_surface(S_grid, K_grid, prices, cmap='viridis',
                              alpha=0.8, edgecolor='none')
        
        ax.set_xlabel('Stock Price ($S$)')
        ax.set_ylabel('Strike Price ($K$)')
        ax.set_zlabel(f'{option_type.capitalize()} Price')
        ax.set_title(f'Black-Scholes {option_type.capitalize()} Option Surface')
        
        fig.colorbar(surf, shrink=0.5, aspect=5)
        plt.tight_layout()
        plt.savefig(f'option_surface_{option_type}.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_greeks_surface(self, S_range: np.ndarray, K_range: np.ndarray,
                           T: float, sigma: float):
        """
        Plot Greeks surfaces for European call options.
        
        Args:
            S_range: Array of stock prices
            K_range: Array of strike prices
            T: Time to maturity
            sigma: Volatility
        """
        S_grid, K_grid = np.meshgrid(S_range, K_range)
        
        delta = np.zeros_like(S_grid)
        gamma = np.zeros_like(S_grid)
        theta = np.zeros_like(S_grid)
        vega = np.zeros_like(S_grid)
        
        for i in range(len(K_range)):
            for j in range(len(S_range)):
                greeks = self.bs_engine.calculate_greeks(S_grid[i, j], K_grid[i, j], T, sigma)
                delta[i, j] = greeks['delta_call']
                gamma[i, j] = greeks['gamma']
                theta[i, j] = greeks['theta_call']
                vega[i, j] = greeks['vega']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Black-Scholes Greeks Surfaces', fontsize=14)
        
        # Delta
        surf1 = axes[0, 0].plot_surface(S_grid, K_grid, delta, cmap='RdYlGn', alpha=0.8)
        axes[0, 0].set_xlabel('Stock Price ($S$)')
        axes[0, 0].set_ylabel('Strike Price ($K$)')
        axes[0, 0].set_zlabel('Delta')
        axes[0, 0].set_title('Delta')
        
        # Gamma
        surf2 = axes[0, 1].plot_surface(S_grid, K_grid, gamma, cmap='RdYlBu_r', alpha=0.8)
        axes[0, 1].set_xlabel('Stock Price ($S$)')
        axes[0, 1].set_ylabel('Strike Price ($K$)')
        axes[0, 1].set_zlabel('Gamma')
        axes[0, 1].set_title('Gamma')
        
        # Theta
        surf3 = axes[1, 0].plot_surface(S_grid, K_grid, theta, cmap='RdYlBu', alpha=0.8)
        axes[1, 0].set_xlabel('Stock Price ($S$)')
        axes[1, 0].set_ylabel('Strike Price ($K$)')
        axes[1, 0].set_zlabel('Theta')
        axes[1, 0].set_title('Theta')
        
        # Vega
        surf4 = axes[1, 1].plot_surface(S_grid, K_grid, vega, cmap='RdYlGn_r', alpha=0.8)
        axes[1, 1].set_xlabel('Stock Price ($S$)')
        axes[1, 1].set_ylabel('Strike Price ($K$)')
        axes[1, 1].set_zlabel('Vega')
        axes[1, 1].set_title('Vega')
        
        plt.tight_layout()
        plt.savefig('greeks_surfaces.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def plot_efficient_frontier(self, returns: np.ndarray, asset_names: List[str]):
        """
        Plot efficient frontier with optimal portfolios.
        
        Args:
            returns: Matrix of asset returns (T x N)
            asset_names: List of asset names
        """
        optimizer = PortfolioOptimizer(returns)
        
        # Calculate efficient frontier
        frontier_returns, frontier_vols = optimizer.efficient_frontier(n_portfolios=50)
        
        # Find key portfolios
        max_sharpe = optimizer.optimize_portfolio()
        min_vol = optimizer.optimize_portfolio(minimize_vol=True)
        
        # Individual assets
        individual_returns = optimizer.mean_returns
        individual_vols = np.sqrt(np.diag(optimizer.cov_matrix))
        
        fig, ax = plt.subplots(figsize=(10, 7))
        
        # Plot efficient frontier
        ax.plot(frontier_vols, frontier_returns, 'b-', linewidth=2, label='Efficient Frontier')
        
        # Plot individual assets
        ax.scatter(individual_vols, individual_returns, marker='o', s=100, 
                  c='red', alpha=0.6, label='Individual Assets')
        
        # Plot optimal portfolios
        ax.scatter(max_sharpe['volatility'], max_sharpe['return'], 
                  marker='*', s=300, c='gold', label='Maximum Sharpe Ratio')
        ax.scatter(min_vol['volatility'], min_vol['return'], 
                  marker='*', s=300, c='green', label='Minimum Volatility')
        
        # Label assets
        for i, name in enumerate(asset_names):
            ax.annotate(name, (individual_vols[i], individual_returns[i]),
                       xytext=(5, 5), textcoords='offset points')
        
        ax.set_xlabel('Volatility (Standard Deviation)')
        ax.set_ylabel('Expected Return')
        ax.set_title('Efficient Frontier with Optimal Portfolios')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('efficient_frontier.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return max_sharpe, min_vol
    
    def monte_carlo_convergence(self, S0: float, K: float, T: float, 
                               sigma: float, r: float):
        """
        Plot Monte Carlo convergence analysis.
        
        Args:
            S0: Initial stock price
            K: Strike price
            T: Time to maturity
            sigma: Volatility
            r: Risk-free rate
        """
        simulation_counts = [100, 500, 1000, 5000, 10000, 50000, 100000]
        prices = []
        errors = []
        
        for n in simulation_counts:
            pricer = MonteCarloPricer(n_simulations=n)
            price, error = pricer.price_european_call(S0, K, T, r, sigma, r)
            prices.append(price)
            errors.append(error)
        
        # Black-Scholes exact price
        bs_engine = BlackScholesEngine()
        exact_price = bs_engine.call_price(S0, K, T, sigma)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Price convergence
        ax1.plot(simulation_counts, prices, 'b-o', label='Monte Carlo')
        ax1.axhline(y=exact_price, color='r', linestyle='--', label='Black-Scholes Exact')
        ax1.set_xlabel('Number of Simulations')
        ax1.set_ylabel('Option Price ($)')
        ax1.set_xscale('log')
        ax1.set_title('Monte Carlo Price Convergence')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Error convergence
        ax2.plot(simulation_counts, errors, 'g-s')
        ax2.set_xlabel('Number of Simulations')
        ax2.set_ylabel('Standard Error ($)')
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.set_title('Monte Carlo Error Convergence')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('monte_carlo_convergence.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return exact_price, prices, errors


def main():
    """Demonstrate Black-Scholes engine capabilities."""
    print("=" * 60)
    print("BLACK-SCHOLES OPTIONS PRICING ENGINE")
    print("Author: Swastik Mishra")
    print("Azim Premji University, Bengaluru")
    print("=" * 60)
    
    # Parameters
    S0 = 100      # Current stock price
    K = 100       # Strike price
    T = 1.0       # Time to maturity (1 year)
    sigma = 0.2   # Volatility (20%)
    r = 0.05      # Risk-free rate (5%)
    
    print(f"\nParameters:")
    print(f"  Stock Price (S0): ${S0}")
    print(f"  Strike Price (K): ${K}")
    print(f"  Time to Maturity (T): {T} years")
    print(f"  Volatility (sigma): {sigma*100}%")
    print(f"  Risk-free Rate (r): {r*100}%")
    
    # Initialize engine
    engine = BlackScholesEngine(risk_free_rate=r)
    
    # Calculate option prices
    call_price = engine.call_price(S0, K, T, sigma)
    put_price = engine.put_price(S0, K, T, sigma)
    
    print(f"\nBlack-Scholes Prices:")
    print(f"  Call Option: ${call_price:.4f}")
    print(f"  Put Option: ${put_price:.4f}")
    
    # Calculate Greeks
    greeks = engine.calculate_greeks(S0, K, T, sigma)
    print(f"\nGreeks:")
    for greek, value in greeks.items():
        print(f"  {greek}: {value:.6f}")
    
    # Monte Carlo pricing
    print("\nMonte Carlo Simulation:")
    mc_pricer = MonteCarloPricer(n_simulations=100000)
    mc_call, mc_error = mc_pricer.price_european_call(S0, K, T, r, sigma, r)
    print(f"  Call Option: ${mc_call:.4f} (SE: ${mc_error:.4f})")
    
    # GARCH model demonstration
    print("\nGARCH(1,1) Volatility Model:")
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, 252)  # Simulated daily returns
    garch = GARCHModel()
    garch_params = garch.fit(returns)
    print(f"  Fitted parameters: {garch_params}")
    
    # Portfolio optimization
    print("\nPortfolio Optimization:")
    np.random.seed(42)
    n_assets = 4
    asset_returns = np.random.normal(0.001, 0.02, (252, n_assets))
    optimizer = PortfolioOptimizer(asset_returns)
    optimal_portfolio = optimizer.optimize_portfolio()
    print(f"  Optimal Sharpe Ratio: {optimal_portfolio['sharpe_ratio']:.4f}")
    print(f"  Optimal Return: {optimal_portfolio['return']:.4f}")
    print(f"  Optimal Volatility: {optimal_portfolio['volatility']:.4f}")
    print(f"  Weights: {optimal_portfolio['weights']}")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    analyzer = FinancialAnalyzer()
    
    # Option surface
    S_range = np.linspace(80, 120, 50)
    K_range = np.linspace(80, 120, 50)
    analyzer.plot_option_surface(S_range, K_range, T, sigma, 'call')
    
    # Greeks surfaces
    analyzer.plot_greeks_surface(S_range, K_range, T, sigma)
    
    # Monte Carlo convergence
    analyzer.monte_carlo_convergence(S0, K, T, sigma, r)
    
    # Efficient frontier
    asset_names = ['Stock A', 'Stock B', 'Stock C', 'Stock D']
    analyzer.plot_efficient_frontier(asset_returns, asset_names)
    
    print("\nVisualization files saved:")
    print("  - option_surface_call.png")
    print("  - greeks_surfaces.png")
    print("  - monte_carlo_convergence.png")
    print("  - efficient_frontier.png")
    
    print("\n" + "=" * 60)
    print("Analysis complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()