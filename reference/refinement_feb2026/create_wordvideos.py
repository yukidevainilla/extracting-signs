import os
import re
import shutil
import pickle
import warnings
from os import walk

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import norm

from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

from video_utils import *
from similarity import *

warnings.simplefilter(action="ignore", category=FutureWarning)


def create_word_videos_base(
    L_word_names,
    Lwords,
    seq_threshold=3,
    sim_threshold=0.4,
    L_threshold=0.5,
    path_to_dict="New_segmented_videos",
    feature_path="video-swin-features/",
    n_max=1000,
    clustering=True,
    viz_clusters=True,
    video_path="LSF-videos/",
    df_path="mediapi_train_clean1.csv",
    Negative_ex=True,
):
    """Create a dictionary with folders for each label.
    Each folder contains :
        - captured videos of the sign (possibly sorted in Kmeans folders if clustering = True)
        - label.csv : informations about the captured signs (video id, signer id, nb of frames, start frame, end frame, mid frame )
        - d_Lplus : dictionnary {vid : L+}
        - d_Lmoins : dictionnary {vid : L-}
    """

    os.makedirs(path_to_dict, exist_ok=True)  # create Dictionnary folder

    df_train = None
    if df_path is not None:
        df_train = pd.read_csv(df_path)  # load metadata csv from Mediapi-RGB

    for i, word in enumerate(L_word_names):
        path_word = path_to_dict + word
        os.makedirs(path_word, exist_ok=True)  # create word folder to save captured signs

        # reset results per word
        results = None

        sim = Similarity(
            L_video_id=None,
            label=word,
            L_word=Lwords[i],
            feature_path=feature_path,
            pr=True,
            n_max=n_max,
        )

        if sim.Video_nb > 1:
            d_L, d_plus, d_moins = sim.collect_L(
                sim_threshold=sim_threshold, Negative_ex=Negative_ex
            )
            L_positive_videos_id = sim.L_positive_video_id

            for v_id in L_positive_videos_id:
                L_frames = sim.track_frames(
                    d_L[v_id], L_threshold=L_threshold, seq_threshold=seq_threshold
                )
                if len(L_frames) == 0:
                    continue

                vid_path = video_path + v_id + ".mp4"

                # If you later want signer_id, keep this; currently not stored in df1
                # s_id = None
                # if df_train is not None:
                #     s_id = int(df_train.loc[df_train["video_id"] == v_id, "signer_id_deepface"].item())

                for l in range(len(L_frames)):
                    path_out = path_word + "/" + v_id + "_" + str(l) + ".mp4"
                    frames2video(vid_path, path_out, L_frames[l])

                    mid = int(len(L_frames[l]) / 2)
                    mid_frame = L_frames[l][mid]
                    start_frame = L_frames[l][0]
                    end_frame = L_frames[l][-1]

                    df1 = pd.DataFrame(
                        {
                            "video_ids": [v_id + "_" + str(l)],
                            "frames_nb": [len(L_frames[l])],
                            "start_frame": [start_frame],
                            "end_frame": [end_frame],
                            "mid_frame": [mid_frame],
                        }
                    )

                    # concat without assuming results exists
                    if results is None:
                        results = df1
                    else:
                        results = pd.concat([results, df1], ignore_index=True)

            # save files (even if results is None, the pkl can still be useful)
            pickle.dump(d_plus, open(path_word + "/d_Lplus.pkl", "wb"))
            pickle.dump(d_moins, open(path_word + "/d_Lmoins.pkl", "wb"))

            if results is not None and len(results) > 0:
                results.to_csv(path_word + f"/{word}.csv", index=False)

        # If sim.Video_nb <= 1 OR no clips extracted, don't crash
        if results is not None and len(results) > 0:
            # Clustering only if meaningful
            if clustering is True and len(results) > 3:
                cluster(path_word, results, feature_path, viz_clusters)

        # delete empty subfolders inside the word folder (keep word folder itself)
        folders_names = next(walk(path_word), (None, None, []))[1]
        try:
            for folder in folders_names:
                folder_path = path_word + "/" + folder
                if len(os.listdir(folder_path)) == 0:
                    print("remove ", folder)
                    shutil.rmtree(folder_path)
        except Exception:
            pass


def create_word_videos_signer(
    L_word_names,
    Lwords,
    L_noword,
    L_word_neg,
    seq_threshold=3,
    sim_threshold=0.6,
    L_threshold=0.5,
    path_to_dict="New_segmented_videos",
    feature_path="video-swin-features/",
    n_max=100,
    clustering=True,
    viz_clusters=True,
    video_path="LSF-videos/",
    df_path="mediapi_train_clean1.csv",
):
    """
    NOTE: This function still depends on Similarity supporting L_nowords and L_word_neg,
    which your current Similarity class does NOT define.
    Keep it for later, but it will error if used as-is.
    """

    os.makedirs(path_to_dict, exist_ok=True)
    df_train = pd.read_csv(df_path)
    L_signer_ids = list(np.unique(df_train["signer_id_deepface"].values.tolist()))

    for i, word in enumerate(L_word_names):
        path_word = path_to_dict + word
        os.makedirs(path_word, exist_ok=True)

        results = None

        for s_id in L_signer_ids:
            print(f"similarity with signer {s_id}")

            sim = Similarity(
                L_video_id=list(df_train[df_train.signer_id_deepface == s_id].video_id),
                label=word,
                L_word=Lwords[i],
                feature_path=feature_path,
                pr=True,
                # These will break unless Similarity supports them:
                # L_nowords=L_noword[i],
                n_max=n_max,
                # L_word_neg=L_word_neg[i],
            )

            if sim.Video_nb > 1:
                d_L, d_plus, d_moins = sim.collect_L(sim_threshold=sim_threshold, Negative_ex=True)
                L_positive_videos_id = sim.L_positive_video_id

                for v_id in L_positive_videos_id:
                    L_frames = sim.track_frames(d_L[v_id], L_threshold=L_threshold, seq_threshold=seq_threshold)
                    if len(L_frames) == 0:
                        continue

                    vid_path = video_path + v_id + ".mp4"
                    os.makedirs(path_word + "/c" + str(int(s_id)), exist_ok=True)

                    for l in range(len(L_frames)):
                        path_out = path_word + "/c" + str(int(s_id)) + "/" + v_id + "_" + str(l) + ".mp4"

                        if len(L_frames[l]) <= 16:
                            frames2video(vid_path, path_out, L_frames[l])
                            used_frames = L_frames[l]
                        else:
                            mid = int(len(L_frames[l]) / 2)
                            used_frames = L_frames[l][mid - 8 : mid + 7]
                            frames2video(vid_path, path_out, used_frames)

                        mid = int(len(used_frames) / 2)
                        mid_frame = used_frames[mid]
                        start_frame = used_frames[0]
                        end_frame = used_frames[-1]

                        df1 = pd.DataFrame(
                            {
                                "video_ids": [v_id + "_" + str(l)],
                                "signer_id": [s_id],
                                "frames_nb": [len(used_frames)],
                                "start_frame": [start_frame],
                                "end_frame": [end_frame],
                                "mid_frame": [mid_frame],
                            }
                        )

                        if results is None:
                            results = df1
                        else:
                            results = pd.concat([results, df1], ignore_index=True)

                pickle.dump(d_plus, open(path_word + "/c" + str(int(s_id)) + "/d_Lplus.pkl", "wb"))
                pickle.dump(d_moins, open(path_word + "/c" + str(int(s_id)) + "/d_Lmoins.pkl", "wb"))

        if results is not None and len(results) > 0:
            results.to_csv(path_word + "/confidence_scores.csv", index=False)

            if clustering is True and len(results) > 3:
                cluster(path_word, results, feature_path, viz_clusters)

        # delete empty folders
        folders_names = next(walk(path_word), (None, None, []))[1]
        try:
            for folder in folders_names:
                folder_path = path_word + "/" + folder
                if len(os.listdir(folder_path)) == 0:
                    print("remove ", folder)
                    shutil.rmtree(folder_path)
        except Exception:
            pass


def cluster(path_word, results, feature_path, viz_clusters):
    """
    Do clustering with captured videos from a word folder.

    Args:
        path_word (str): The path to the word folder
        results (pd.DataFrame): The dataframe containing the results
        feature_path (str): The path to the features folder
        viz_clusters (bool): Whether to visualize/save the clusters plot
    """

    folders_names = next(walk(path_word), (None, None, []))[1]

    if results is None or len(results) <= 3:
        return

    Embs = None

    for i in range(len(results)):
        video_id = results.iloc[i].video_ids
        video_crop = "_".join(video_id.split("_")[:-1])
        video_feature_path = feature_path + video_crop + ".npy"
        mid_frame = int(results.iloc[i].mid_frame)

        features = np.load(video_feature_path)
        # safety clamp in case mid_frame is out of bounds
        mid_frame = max(0, min(mid_frame, features.shape[0] - 1))

        feature = features[mid_frame, :].reshape(1, -1)
        feature = feature / norm(feature)

        if Embs is None:
            Embs = np.zeros((len(results), feature.shape[-1]))
        Embs[i] = feature

    # Visualization (save reliably; no plt.show())
    if viz_clusters is True:
        n_components = 3
        pca = PCA(n_components=n_components).fit(Embs)
        reduced_data = pca.transform(Embs)
        print(f"pca explained ratio : {pca.explained_variance_ratio_.sum()}")

        fig = plt.figure(figsize=(8, 6))
        plt.scatter(reduced_data[:, 0], reduced_data[:, 1])
        plt.title("PCA(2D) of mid-frame embeddings")
        plt.tight_layout()
        fig.savefig(path_word + "/clusters.png", dpi=200)
        plt.close(fig)

    # First compute variance to decide whether we need to cluster
    kmeans = KMeans(n_clusters=1, random_state=0).fit(Embs)
    cluster_centers = kmeans.cluster_centers_
    v = norm(Embs - cluster_centers[0], axis=1).mean()

    os.makedirs(path_word + "/Kmeans0", exist_ok=True)

    if v < 0.35:
        print(f"Var = {v}, we don't need to cluster.")
        for fn in folders_names:
            files_names = os.listdir(path_word + "/" + fn)
            for file in files_names:
                vid_path = path_word + "/" + fn + "/" + file
                video_path_final = path_word + "/Kmeans0/" + file
                shutil.copy(vid_path, video_path_final)
    else:
        # Silhouette method to choose number of clusters
        range_n_clusters = [2, 3, 4]
        L_silhouette = []

        for n_clusters in range_n_clusters:
            if len(Embs) > n_clusters:
                clusterer = KMeans(n_clusters=n_clusters)
                cluster_labels = clusterer.fit_predict(Embs)
                silhouette_avg = silhouette_score(Embs, cluster_labels)
                L_silhouette.append(silhouette_avg)
                print("For n_clusters =", n_clusters, "The average silhouette_score is :", silhouette_avg)

        if len(L_silhouette) == 0 or max(L_silhouette) < 0.18:
            best = None if len(L_silhouette) == 0 else max(L_silhouette)
            print(f"max silhouette score = {best}. We don't need to cluster")
            for fn in folders_names:
                files_names = os.listdir(path_word + "/" + fn)
                for file in files_names:
                    vid_path = path_word + "/" + fn + "/" + file
                    video_path_final = path_word + "/Kmeans0/" + file
                    shutil.copy(vid_path, video_path_final)
        else:
            n_clusters = int(np.argmax(L_silhouette) + 2)

            print(f"Var = {v} and max silhouette score = {max(L_silhouette)}, we need to cluster.")
            print(f"{n_clusters} clustering")

            kmeans = KMeans(n_clusters=n_clusters).fit(Embs)

            d_kmeanslabels = {vid: int(lbl) for vid, lbl in zip(results.video_ids, kmeans.labels_)}

            # Create cluster folders
            p_kmeans = path_word + "/Kmeans"
            for k in range(n_clusters):
                os.makedirs(p_kmeans + str(k), exist_ok=True)

            # Sorting videos into clusters
            if len(folders_names) > 0:
                for c in folders_names:
                    files_names = os.listdir(path_word + "/" + c)
                    for file in files_names:
                        if file.endswith(".mp4"):
                            src = path_word + "/" + c + "/" + file
                            key = re.sub(r"\.mp4$", "", file)
                            dst = p_kmeans + str(d_kmeanslabels.get(key, 0)) + "/" + file
                            shutil.copy(src, dst)
            else:
                for video_id in results.video_ids:
                    src = path_word + "/" + video_id + ".mp4"
                    dst = p_kmeans + str(d_kmeanslabels.get(video_id, 0)) + "/" + video_id + ".mp4"
                    shutil.move(src, dst)
