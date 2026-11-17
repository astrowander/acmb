#pragma once
#include <atomic>
#include <list>
#include <memory>
#include <mutex>
#include <cstddef>

namespace acmb::gui
{
// One generation per element. Invalidation also rejects late worker results.
struct PreviewCacheGeneration { std::atomic<bool> valid{true}; };
struct PreviewCacheKey
{
    int frame, width, height;
    bool forNextElement, fullSize;
    bool native = false;
    bool operator==(const PreviewCacheKey&) const = default;
};

template<class Frame>
class PreviewFrameCache
{
    struct Entry
    {
        std::weak_ptr<PreviewCacheGeneration> generation;
        PreviewCacheKey key;
        std::shared_ptr<const Frame> frame;
        size_t bytes;
    };
    std::mutex _mutex;
    std::list<Entry> _entries;
    size_t _bytes = 0;
    const size_t _budget;

    void Prune()
    {
        for (auto it = _entries.begin(); it != _entries.end();)
        {
            auto generation = it->generation.lock();
            if (!generation || !generation->valid.load())
            {
                _bytes -= it->bytes;
                it = _entries.erase(it);
            }
            else ++it;
        }
    }
public:
    explicit PreviewFrameCache(size_t budget) : _budget(budget) {}

    std::shared_ptr<const Frame> Find(const std::shared_ptr<PreviewCacheGeneration>& generation,
        PreviewCacheKey key)
    {
        std::lock_guard lock(_mutex);
        Prune();
        for (auto it = _entries.begin(); it != _entries.end(); ++it)
            if (it->generation.lock() == generation && it->key == key)
            {
                auto result = it->frame;
                _entries.splice(_entries.begin(), _entries, it);
                return result;
            }
        return {};
    }

    void Store(const std::shared_ptr<PreviewCacheGeneration>& generation, PreviewCacheKey key,
        std::shared_ptr<const Frame> frame, size_t bytes)
    {
        std::lock_guard lock(_mutex);
        Prune();
        if (!generation->valid.load() || bytes > _budget) return;
        for (auto it = _entries.begin(); it != _entries.end();)
            if (it->generation.lock() == generation && it->key == key)
            {
                _bytes -= it->bytes;
                it = _entries.erase(it);
            }
            else ++it;
        while (!_entries.empty() && _bytes > _budget - bytes)
        {
            _bytes -= _entries.back().bytes;
            _entries.pop_back();
        }
        _entries.push_front({generation, key, std::move(frame), bytes});
        _bytes += bytes;
    }

    void Invalidate(const std::shared_ptr<PreviewCacheGeneration>& generation)
    {
        std::lock_guard lock(_mutex);
        generation->valid.store(false);
        Prune();
    }
};
}
