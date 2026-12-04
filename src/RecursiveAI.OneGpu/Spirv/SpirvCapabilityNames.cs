namespace RecursiveAI.OneGpu.Spirv;

/// <summary>Names of SPIR-V capabilities, for error messages.</summary>
internal static class SpirvCapabilityNames
{
    /// <summary>The specification's name for a capability value, or its number when the grammar has none.</summary>
    public static string Name(uint capability)
    {
        var values = SpirvGrammar.CapabilityValues;
        var lo = 0;
        var hi = values.Length - 1;
        while (lo <= hi)
        {
            var mid = (lo + hi) >>> 1;
            uint v = values[mid];
            if (v == capability)
            {
                return SpirvGrammar.CapabilityNameList.Split(',')[mid];
            }

            if (v < capability)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid - 1;
            }
        }

        return capability.ToString(System.Globalization.CultureInfo.InvariantCulture);
    }
}
