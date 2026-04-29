using DeepPySR
using Test
using Random
using DynamicExpressions
using LossFunctions

@testset "New Features" begin
    # 1. Test Options with new fields
    options = Options(;
        use_mdl=true,
        use_nsga2=true,
        use_lexicase=true,
        use_hotspot_protection=true,
        optimizer_restart_strategy=:sobol
    )
    @test options.use_mdl == true
    @test options.use_nsga2 == true
    @test options.use_lexicase == true
    @test options.use_hotspot_protection == true
    @test options.optimizer_restart_strategy == :sobol

    # 2. Test MDL Cost Calculation
    dataset = Dataset(randn(Float32, 2, 100), randn(Float32, 100))
    # Create a dummy member
    tree = Node(Float32; feature=1) # x1
    expr = DeepPySR.create_expression(tree, options, dataset)
    member = DeepPySR.PopMemberModule.PopMember(expr, 1.0f0, 1.0f0, options)
    
    # MDL cost: log(loss) + k * log(n) / n
    # k = nodes + 8 * constants = 1 + 8*0 = 1
    # n = 100
    # loss = 1.0, log(loss) = 0.0
    # cost = 0.0 + 1 * log(100) / 100 = 4.605 / 100 = 0.04605
    cost = DeepPySR.LossFunctionsModule.loss_to_cost(1.0f0, false, 1.0f0, member, options, 1, dataset)
    @test cost ≈ log(100) / 100 atol=1e-5

    # 3. Test NSGA-II Selection (via _best_of_sample)
    options_nsga2 = Options(; use_nsga2=true, tournament_selection_n=3)
    dataset_dummy = Dataset(randn(Float32, 2, 10), randn(Float32, 10))
    # Create 3 members: 
    # 1. low loss, high complexity
    # 2. high loss, low complexity
    # 3. high loss, high complexity (dominated)
    m1 = DeepPySR.PopMemberModule.PopMember(DeepPySR.create_expression(Node(Float32; feature=1), options_nsga2, dataset_dummy), 0.1f0, 0.1f0, options_nsga2) # complexity 1
    m2 = DeepPySR.PopMemberModule.PopMember(DeepPySR.create_expression(Node(1, Node(Float32; feature=1), Node(Float32; feature=2)), options_nsga2, dataset_dummy), 0.01f0, 0.01f0, options_nsga2) # complexity 3
    m3 = DeepPySR.PopMemberModule.PopMember(DeepPySR.create_expression(Node(1, Node(Float32; feature=1), Node(Float32; feature=2)), options_nsga2, dataset_dummy), 0.5f0, 0.5f0, options_nsga2) # complexity 3, dominated by m2
    
    members = [m1, m2, m3]
    best = DeepPySR.PopulationModule._best_of_sample(members, nothing, DeepPySR.AdaptiveParsimonyModule.RunningSearchStatistics(; options=options_nsga2), options_nsga2)
    # best should be m1 or m2 (non-dominated), but definitely not m3
    @test best != m3

    # 4. Test Lexicase Selection
    options_lex = Options(; use_lexicase=true, tournament_selection_n=2)
    # m1: good on first half, bad on second
    # m2: bad on first half, good on second
    X = [1.0f0 2.0f0; 3.0f0 4.0f0] # 2 features, 2 points
    y = [1.0f0, 4.0f0]
    dataset_lex = Dataset(X, y)
    
    # Tree 1: x1. At (1,3), pred is 1. At (2,4), pred is 2. Losses: (0, 4)
    # Tree 2: x2. At (1,3), pred is 3. At (2,4), pred is 4. Losses: (4, 0)
    t1 = DeepPySR.create_expression(Node(Float32; feature=1), options_lex, dataset_lex)
    t2 = DeepPySR.create_expression(Node(Float32; feature=2), options_lex, dataset_lex)
    m1_lex = DeepPySR.PopMemberModule.PopMember(t1, 2.0f0, 2.0f0, options_lex)
    m2_lex = DeepPySR.PopMemberModule.PopMember(t2, 2.0f0, 2.0f0, options_lex)
    
    # Run lexicase multiple times to ensure it picks both depending on the shuffled cases
    chosen = [DeepPySR.PopulationModule._best_of_sample([m1_lex, m2_lex], dataset_lex, DeepPySR.AdaptiveParsimonyModule.RunningSearchStatistics(; options=options_lex), options_lex) for _ in 1:20]
    @test m1_lex in chosen
    @test m2_lex in chosen

    # 5. Test Advanced Constant Optimization
    options_lm = Options(; binary_operators=(+, *, -, /), optimizer_algorithm="LM", elementwise_loss=L2DistLoss())
    # LM should work if loss is MSE (L2DistLoss)
    # * is index 2
    X_lm = randn(Float32, 1, 100)
    y_lm = 3.5f0 .* X_lm[1, :]
    dataset_lm = Dataset(X_lm, y_lm)
    tree_lm = DeepPySR.create_expression(Node(2, Node(Float32; feature=1), Node(Float32; val=1.0f0)), options_lm, dataset_lm) # x1 * c
    member_lm = DeepPySR.PopMemberModule.PopMember(tree_lm, 10.0f0, 10.0f0, options_lm)
    
    new_member, evals = DeepPySR.ConstantOptimizationModule.optimize_constants(dataset_lm, member_lm, options_lm)
    # Constant should be close to 3.5
    @test DeepPySR.ConstantOptimizationModule.get_scalar_constants(new_member.tree)[1][1] ≈ 3.5f0 atol=1e-3

    # 6. Test Hot-spot Protection
    options_hot = Options(; binary_operators=(+, *, -, /), use_hotspot_protection=true)
    hof = HallOfFame(options_hot, dataset)
    # Set a member in HoF
    hof.exists[3] = true
    # Tree: x1 + 1.5. + is index 1
    hof.members[3] = DeepPySR.PopMemberModule.PopMember(DeepPySR.create_expression(Node(1, Node(Float32; feature=1), Node(Float32; val=1.5f0)), options_hot, dataset), 0.0f0, 0.0f0, options_hot)
    # Set another one to pass the threshold of 2
    hof.exists[4] = true
    hof.members[4] = DeepPySR.PopMemberModule.PopMember(DeepPySR.create_expression(Node(1, Node(Float32; feature=1), Node(Float32; val=1.5f0)), options_hot, dataset), 0.1f0, 0.1f0, options_hot)
    
    rss = DeepPySR.AdaptiveParsimonyModule.RunningSearchStatistics(; options=options_hot)
    DeepPySR.HallOfFameModule.update_stable_subtrees!(hof, rss, options_hot)
    
    # Stable subtrees should contain "x1 + 1.5" or its parts
    @test !isempty(rss.stable_subtrees)
end
