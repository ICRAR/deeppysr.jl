@testitem "Test whether the precompilation script works." begin
    using MyPySR

    MyPySR.do_precompilation(Val(:compile))
end
