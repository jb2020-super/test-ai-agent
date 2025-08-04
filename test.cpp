void updateLK(std::unordered_map<int,PersonEntry>& personEntries, std::vector<cv::Mat>& pyramidImagesPrevious,
                std::vector<cv::Mat>& pyramidImagesCurrent, const cv::Mat& imagePrevious,
                const cv::Mat& imageCurrent, const int numberFramesToDeletePerson)
{
    try
    {
        // Get all key values
        // Otherwise, `erase` provokes core dumped when removing elements
        std::vector<int> keyValues;
        keyValues.reserve(personEntries.size());
        for (const auto& entry : personEntries)
            keyValues.emplace_back(entry.first);
        // Update or remove elements
        for (auto& key : keyValues)
        {
            auto& element = personEntries[key];

            // Remove keypoint
            if (element.counterLastDetection++ > numberFramesToDeletePerson)
                personEntries.erase(key);
            // Update all keypoints for that entry
            else
            {
                PersonEntry personEntry;
                personEntry.counterLastDetection = element.counterLastDetection;
                #ifdef LK_CUDA
                    UNUSED(pyramidImagesPrevious);
                    UNUSED(pyramidImagesCurrent);
                    pyramidalLKGpu(element.keypoints, personEntry.keypoints, element.status,
                                    imagePrevious, imageCurrent, 3, 21);
                #else
                    pyramidalLKCpu(element.keypoints, personEntry.keypoints, pyramidImagesPrevious,
                                    pyramidImagesCurrent, element.status, imagePrevious, imageCurrent, 3, 21);
                #endif
                personEntry.status = element.status;
                element = personEntry;
            }
        }
    }
    catch (const std::exception& e)
    {
        error(e.what(), __LINE__, __FUNCTION__, __FILE__);
    }
}
