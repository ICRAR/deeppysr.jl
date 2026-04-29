@testitem "Aqua quality checks" begin
    using DeepPySR
    using Aqua

    Aqua.test_all(DeepPySR; ambiguities=false)

    Aqua.test_ambiguities(DeepPySR)
end
