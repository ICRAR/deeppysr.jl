@testitem "Aqua quality checks" begin
    using MyPySR
    using Aqua

    Aqua.test_all(MyPySR; ambiguities=false)

    Aqua.test_ambiguities(MyPySR)
end
