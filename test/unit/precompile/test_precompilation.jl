@testitem "Test whether the precompilation script works." begin
    using DeepPySR

    DeepPySR.do_precompilation(Val(:compile))
end
