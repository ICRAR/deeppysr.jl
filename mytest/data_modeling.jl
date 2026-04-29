"""
    data_modeling.jl

Load data from CSV, perform symbolic regression, and calculate R² scores.
Uses the DeepPySR package to search for equations that model the relationship
between input features (datain) and output (dataout).
"""

using DeepPySR
using CSV
using DataFrames
using Statistics

function load_data(path::String, year::Int=8)
    """
    Load and preprocess data from a CSV file.
    
    Creates a TemplateExpressionSpec that applies parameter transformations
    to specific columns during equation evaluation.
    """
    data = CSV.read(path, DataFrame)
    
    # Get unique child IDs
    dataid = unique(data.child_id)
    
    # Replace commas in column names with underscores
    rename!(data, names(data) .=> replace.(names(data), "," => "_"))
    
    # Define parameters and apply transformations
    params = Dict()
    
    if "occupcode_m_0" in names(data)
        data.occupcode_m_0 .+= 1
        params["occupcode_m_0"] = 10
    end
    if "occupcode_f1_1" in names(data)
        data.occupcode_f1_1 .+= 1
        params["occupcode_f1_1"] = 10
    end
    if "hhincome_0" in names(data)
        params["hhincome_0"] = 4
    end
    if "prepreg_smk" in names(data)
        data.prepreg_smk .+= 1
        params["prepreg_smk"] = 2
    end
    if "prepreg_cig" in names(data)
        data.prepreg_cig .+= 1
        params["prepreg_cig"] = 3
    end
    
    # Split into input and output
    cols_to_drop = ["child_id", "y$(year)bmi", "pred_y$(year)bmi"]
    datain = select(data, Not(cols_to_drop))
    dataout = select(data, "y$(year)bmi")
    
    return dataid, datain, dataout, params
end

function calculate_r2(y_true::Vector, y_pred::Vector)
    """
    Calculate R² (coefficient of determination) score.
    """
    ss_res = sum((y_true .- y_pred) .^ 2)
    ss_tot = sum((y_true .- mean(y_true)) .^ 2)
    return 1 - (ss_res / ss_tot)
end

# Main execution
function main()
    year = 8
    data_path = "/home/00101787/Projects/pgs/analysis/analysis_prsmochl_kan/plots_paper/yr$(year)_kan/data_single.csv"

    println("Loading data from: $data_path")
    dataid, datain, dataout, params = load_data(data_path, year)

    # Convert to matrices for DeepPySR
    X = Matrix(datain)'  # Transpose to (features, samples)
    y = vec(Matrix(dataout))  # Convert to 1D vector

    println("Data shape: X = $(size(X)), y = $(size(y))")
    println("Features: $(names(datain))")
    println("Parameters: $params")

    # Setup symbolic regression with strategy:
    # 1. Start with high complexity (maxsize=40) and large population to use all variables
    # 2. Gradually increase parsimony penalty over time
    # 3. Gradually prune unused variables in later iterations
    options = DeepPySR.Options(;
        binary_operators=[+, *, /, -],
        unary_operators=[sin, cos, exp, log],
        maxsize=40,  # Start with higher complexity
        population_size=100,  # Larger population to explore more
        populations=15,
        ncycles_per_iteration=200,  # More iterations to allow gradual complexity reduction
        adaptive_parsimony_scaling=50.0,  # Gradually increase penalty for complexity
        parsimony=0.001,  # Start with low parsimony
        variable_prune_start=50,  # Start pruning after 50 iterations
        variable_prune_ramp=150,  # Ramp over 150 iterations
        variable_prune_max=0.6f0,  # Gradually prune up to 60% of less useful variables
    )

    println("\nStarting equation search...")
    hall_of_fame = equation_search(X, y; options=options, parallelism=:multithreading)

    println("\nTop equations (by complexity):")
    dominating = calculate_pareto_frontier(hall_of_fame)

    # Initialize best model tracking
    best_r2 = -Inf
    best_member = nothing

    # Calculate predictions and R² for each dominating equation
    println("\nComplexity\tMSE\t\tR²\t\tEquation")
    println("-" ^ 80)

    for member in dominating
        complexity = compute_complexity(member, options)
        loss = member.loss
        equation_str = string_tree(member.tree, options)
        
        # Calculate predictions
        predictions, did_succeed = eval_tree_array(member.tree, X, options)
        
        if did_succeed
            r2 = calculate_r2(y, predictions)
            println("$(complexity)\t\t$(round(loss; digits=4))\t\t$(round(r2; digits=4))\t\t$equation_str")
            
            if r2 > best_r2
                best_r2 = r2
                best_member = member
            end
        else
            println("$(complexity)\t\t$(round(loss; digits=4))\t\tFailed\t\t$equation_str")
        end
    end

    # Report best model
    if !isnothing(best_member)
        println("\n" * "=" ^ 80)
        println("BEST MODEL (highest R²):")
        println("=" ^ 80)
        
        complexity = compute_complexity(best_member, options)
        loss = best_member.loss
        equation_str = string_tree(best_member.tree, options)
        predictions, _ = eval_tree_array(best_member.tree, X, options)
        r2 = calculate_r2(y, predictions)
        
        println("Complexity: $complexity")
        println("MSE: $(round(loss; digits=6))")
        println("R²: $(round(r2; digits=6))")
        println("Equation: $equation_str")
        
        # Calculate RMSE and MAE for reference
        rmse = sqrt(mean((y .- predictions) .^ 2))
        mae = mean(abs.(y .- predictions))
        println("RMSE: $(round(rmse; digits=6))")
        println("MAE: $(round(mae; digits=6))")
    end

    println("\nDone!")
end

main()
