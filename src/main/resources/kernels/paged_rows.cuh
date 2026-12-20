// KvPages.BlockSize logical positions per physical page. The host uploads two 64-bit
// words per decode row; each table entry points at the start of a whole physical page.
constexpr unsigned KV_PAGE_ROWS = 64;
struct PagedRowPlace {
    const u8* const* pages;
    long long pos;
};
static_assert(sizeof(PagedRowPlace) == 16);
